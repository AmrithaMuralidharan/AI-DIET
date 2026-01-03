import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow import keras
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_CONFIG = {
    'model_file': 'main_diet_model.h5',
    'scaler_file': 'main_diet_scaler.pkl',
    'cliques_file': 'main_diet_cliques.pkl',
    'data_file': 'main_diet_processed.csv',
    'config_file': 'main_diet_config.pkl'
}

# Page configuration
st.set_page_config(
    page_title="AI Diet Recommender",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Enhanced CSS with NO WHITE TEXT
st.markdown("""
<style>
    /* Main Header */
    .main-header {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(120deg, #1f77b4 0%, #2ca02c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        padding: 1rem 0;
    }

    .subtitle {
        text-align: center;
        font-size: 1.4rem;
        color: #333;
        font-weight: 600;
        margin-bottom: 2rem;
    }

    /* Meal Cards */
    .meal-card {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        border-left: 6px solid #1976d2;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }

    .meal-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }

    .meal-card h3 {
        color: #1565c0 !important;
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
    }

    /* Score Badge */
    .score-badge {
        background: linear-gradient(120deg, #2e7d32 0%, #4caf50 100%);
        color: #000 !important;
        padding: 0.6rem 1.2rem;
        border-radius: 25px;
        font-weight: bold;
        font-size: 1.1rem;
        box-shadow: 0 3px 8px rgba(0,0,0,0.2);
    }

    /* Info Boxes */
    .info-box {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border-left: 5px solid #ff9800;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        color: #000 !important;
    }

    .info-box h3 {
        color: #e65100 !important;
        margin-bottom: 0.8rem;
    }

    .info-box p, .info-box ul, .info-box li {
        color: #333 !important;
    }

    /* User Info Section */
    .user-info-section {
        background: linear-gradient(135deg, #4a148c 0%, #7b1fa2 100%);
        color: #000 !important;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 6px 16px rgba(0,0,0,0.2);
    }

    .user-info-section h2 {
        color: #ffd54f !important;
        margin-bottom: 0.5rem;
    }

    .user-info-section p {
        color: #fff9c4 !important;
        font-size: 1.1rem;
    }

    /* Profile Section */
    .profile-header {
        background: linear-gradient(120deg, #1e88e5 0%, #1565c0 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    .profile-header h2 {
        color: #fff !important;
        font-size: 2rem;
        margin-bottom: 0.5rem;
        text-align: center;
    }

    .profile-header p {
        color: #e3f2fd !important;
        text-align: center;
        font-size: 1.1rem;
    }

    /* Feature Cards */
    .feature-card {
        background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%);
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        height: 100%;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }

    .feature-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
    }

    .feature-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }

    .feature-card h3 {
        color: #6a1b9a !important;
        font-size: 1.5rem;
        margin-bottom: 1rem;
    }

    .feature-card p {
        color: #333 !important;
        font-size: 1.1rem;
        line-height: 1.6;
    }

    /* Success/Warning Messages */
    .stSuccess, .stWarning, .stInfo {
        color: #000 !important;
    }

    /* Metric Labels */
    [data-testid="stMetricLabel"] {
        color: #1565c0 !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
    }

    [data-testid="stMetricValue"] {
        color: #2e7d32 !important;
        font-size: 1.8rem !important;
        font-weight: bold !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1565c0;
        padding: 1rem 2rem;
        border-radius: 8px;
        background-color: transparent;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1976d2 !important;
        color: #fff !important;
    }

    /* Buttons */
    .stButton > button {
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.8rem 2rem;
        border-radius: 10px;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.2);
    }

    /* Food item styling */
    .meal-card ul {
        color: #000 !important;
    }

    .meal-card li {
        color: #1a237e !important;
        font-weight: 500;
        margin: 0.5rem 0;
    }

    .meal-card strong {
        color: #0d47a1 !important;
    }
</style>
""", unsafe_allow_html=True)


# Load model and data
@st.cache_resource
def load_model_and_data():
    """Load the trained model and data"""
    try:
        model = keras.models.load_model(MODEL_CONFIG['model_file'], compile=False)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])

        with open(MODEL_CONFIG['scaler_file'], 'rb') as f:
            scaler = pickle.load(f)

        with open(MODEL_CONFIG['cliques_file'], 'rb') as f:
            cliques = pickle.load(f)

        with open(MODEL_CONFIG['config_file'], 'rb') as f:
            config = pickle.load(f)

        # Load processed All_Diets data
        df = pd.read_csv(MODEL_CONFIG['data_file'])

        mental_cols = ['stress_relief', 'mood_boost', 'anxiety_reduction',
                       'sleep_improvement', 'cognitive_function']

        return model, scaler, cliques, df, mental_cols, config
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.info("ℹ️ Please run 'train_main_dataset.py' first!")
        return None, None, None, None, None, None


def recommend_meals(model, df, cliques, scaler, user_profile, mental_cols, config, top_n=5):
    """Generate personalized meal recommendations - NO DIVERSITY FILTER"""
    user_array = np.array([user_profile.get(col, 0.5) for col in mental_cols])

    predictions = []
    seen_meals = set()

    food_name_col = config['columns']['food_name']
    category_col = config['columns'].get('category', 'category')
    calories_col = config['columns']['calories']
    protein_col = config['columns']['protein']

    for clique in cliques:
        meal_id = tuple(sorted(clique))
        if meal_id in seen_meals:
            continue

        seen_meals.add(meal_id)

        meal_foods = []
        total_calories = 0
        categories = []

        for idx in clique:
            food = df.iloc[idx]
            food_name = food[food_name_col]
            meal_foods.append({
                'name': food_name,
                'category': food.get(category_col, 'N/A'),
                'calories': food[calories_col],
                'protein': food[protein_col]
            })
            total_calories += food[calories_col]
            categories.append(food.get(category_col, 'N/A'))

        meal_nutrients = df.iloc[clique][mental_cols].mean().values
        features = np.concatenate([user_array, meal_nutrients]).reshape(1, -1)
        features_scaled = scaler.transform(features)
        score = model.predict(features_scaled, verbose=0)[0][0]

        predictions.append({
            'foods': meal_foods,
            'score': float(score),
            'total_calories': total_calories,
            'categories': list(set(categories))
        })

        # Stop when we have enough candidates
        if len(predictions) >= top_n * 5:
            break

    predictions.sort(key=lambda x: x['score'], reverse=True)
    return predictions[:top_n]


# Initialize session state
if 'user_data' not in st.session_state:
    st.session_state.user_data = {}

# Load model
model, scaler, cliques, df, mental_cols, config = load_model_and_data()

if model is None:
    st.stop()

# ============================================================================
# MAIN APP
# ============================================================================

# Header
st.markdown('<h1 class="main-header">🥗 AI Diet Recommender</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Your Personal Nutrition Assistant for Mental Wellness</p>', unsafe_allow_html=True)

# Two main tabs
tab1, tab2 = st.tabs(["👤 Your Profile", "🍽️ Get Recommendations"])

# ============================================================================
# TAB 1: USER PROFILE
# ============================================================================
with tab1:
    # Header Section
    st.markdown("""
    <div class="profile-header">
        <h2>👤 Build Your Personal Profile</h2>
        <p>Help us understand you better to create the perfect meal plan</p>
    </div>
    """, unsafe_allow_html=True)

    # Three-column feature showcase
    st.markdown("### ✨ Why Your Profile Matters")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🎯</div>
            <h3>Personalized</h3>
            <p>AI analyzes your unique needs and preferences</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <h3>Science-Based</h3>
            <p>Recommendations backed by nutrition research</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">💚</div>
            <h3>Holistic</h3>
            <p>Focus on mental health through nutrition</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Personal Information
    st.markdown("### 📋 Basic Information")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Full Name *", value=st.session_state.user_data.get('name', ''),
                             placeholder="Enter your name")
        age = st.number_input("Age *", min_value=10, max_value=120,
                              value=st.session_state.user_data.get('age', 25))
        gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"],
                              index=0 if 'gender' not in st.session_state.user_data else
                              ["Male", "Female", "Other", "Prefer not to say"].index(
                                  st.session_state.user_data['gender']))

    with col2:
        email = st.text_input("Email (Optional)", value=st.session_state.user_data.get('email', ''),
                              placeholder="your.email@example.com")
        height = st.number_input("Height (cm) *", min_value=100, max_value=250,
                                 value=st.session_state.user_data.get('height', 170))
        weight = st.number_input("Weight (kg) *", min_value=30, max_value=300,
                                 value=st.session_state.user_data.get('weight', 70))

    # Calculate BMI
    if height > 0 and weight > 0:
        bmi = weight / ((height / 100) ** 2)
        bmi_category = "Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
        st.info(f"📊 Your BMI: **{bmi:.1f}** ({bmi_category})")

    st.markdown("---")

    # Mental Health Goals
    st.markdown("### 🎯 Mental Health & Wellness Goals")
    st.markdown("Rate each area based on your current needs (1 = Low Priority, 10 = High Priority)")

    col1, col2 = st.columns(2)

    with col1:
        stress_relief = st.slider("🧘 Stress Relief & Relaxation", 1, 10,
                                  st.session_state.user_data.get('stress_relief', 5),
                                  help="How important is managing stress for you?")

        mood_boost = st.slider("😊 Mood Enhancement", 1, 10,
                               st.session_state.user_data.get('mood_boost', 5),
                               help="Do you want to improve your overall mood?")

        anxiety_reduction = st.slider("🌊 Anxiety Management", 1, 10,
                                      st.session_state.user_data.get('anxiety_reduction', 5),
                                      help="How important is managing anxiety?")

    with col2:
        sleep_improvement = st.slider("😴 Sleep Quality", 1, 10,
                                      st.session_state.user_data.get('sleep_improvement', 5),
                                      help="Do you want better sleep quality?")

        cognitive_function = st.slider("🧠 Focus & Mental Clarity", 1, 10,
                                       st.session_state.user_data.get('cognitive_function', 5),
                                       help="Need better concentration and memory?")

    st.markdown("---")

    # Lifestyle Information
    st.markdown("### 🏃 Lifestyle & Preferences")

    col1, col2 = st.columns(2)

    with col1:
        dietary_restrictions = st.multiselect(
            "Dietary Restrictions / Preferences",
            ["Vegetarian", "Vegan", "Gluten-Free", "Dairy-Free", "Nut Allergy", "None"],
            default=st.session_state.user_data.get('dietary_restrictions', ["None"])
        )

    with col2:
        activity_level = st.select_slider(
            "Physical Activity Level",
            options=["Sedentary", "Light", "Moderate", "Active", "Very Active"],
            value=st.session_state.user_data.get('activity_level', "Moderate")
        )

    # Save Button
    st.markdown("---")

    if st.button("💾 Save Profile & Continue", type="primary", use_container_width=True):
        if not name:
            st.error("❌ Please enter your name!")
        else:
            st.session_state.user_data = {
                'name': name,
                'age': age,
                'gender': gender,
                'email': email,
                'height': height,
                'weight': weight,
                'bmi': bmi if height > 0 and weight > 0 else 0,
                'stress_relief': stress_relief,
                'mood_boost': mood_boost,
                'anxiety_reduction': anxiety_reduction,
                'sleep_improvement': sleep_improvement,
                'cognitive_function': cognitive_function,
                'dietary_restrictions': dietary_restrictions,
                'activity_level': activity_level,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            st.success(
                "✅ Profile saved successfully! Navigate to 'Get Recommendations' tab to see your personalized meal plan.")
            st.balloons()

# ============================================================================
# TAB 2: RECOMMENDATIONS
# ============================================================================
with tab2:
    if not st.session_state.user_data or 'name' not in st.session_state.user_data:
        st.markdown("""
        <div class="info-box">
            <h3>⚠️ Profile Required</h3>
            <p>Please complete your profile in the <strong>'Your Profile'</strong> tab first to get personalized recommendations!</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🚀 Quick Start Guide")
        st.markdown("""
        1. Go to **'Your Profile'** tab
        2. Fill in your basic information
        3. Set your mental health goals
        4. Click **'Save Profile & Continue'**
        5. Come back here for recommendations!
        """)
    else:
        # Display user welcome
        st.markdown(f"""
        <div class="user-info-section">
            <h2>👋 Welcome back, {st.session_state.user_data['name']}!</h2>
            <p>
                Age: {st.session_state.user_data['age']} | 
                Activity: {st.session_state.user_data['activity_level']} | 
                BMI: {st.session_state.user_data.get('bmi', 0):.1f}
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Mental Health Profile Display
        st.markdown("### 🎯 Your Mental Health Profile")

        cols = st.columns(5)
        profile_data = [
            ("🧘 Stress", st.session_state.user_data['stress_relief'], "#ff6b6b"),
            ("😊 Mood", st.session_state.user_data['mood_boost'], "#4ecdc4"),
            ("🌊 Anxiety", st.session_state.user_data['anxiety_reduction'], "#45b7d1"),
            ("😴 Sleep", st.session_state.user_data['sleep_improvement'], "#96ceb4"),
            ("🧠 Focus", st.session_state.user_data['cognitive_function'], "#ffeaa7")
        ]

        for col, (label, value, color) in zip(cols, profile_data):
            col.metric(label, f"{value}/10")

        st.markdown("---")

        # Settings
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown("### 🍽️ Generate Your Meal Plan")
        with col2:
            num_recommendations = st.selectbox("Number of meals", [3, 5, 10], index=1)

        # Generate Button
        if st.button("🔍 Get My Personalized Meal Plan", type="primary", use_container_width=True):
            with st.spinner("🤖 AI is analyzing your profile and creating the perfect meal plan..."):
                user_profile = {
                    'stress_relief': st.session_state.user_data['stress_relief'] / 10,
                    'mood_boost': st.session_state.user_data['mood_boost'] / 10,
                    'anxiety_reduction': st.session_state.user_data['anxiety_reduction'] / 10,
                    'sleep_improvement': st.session_state.user_data['sleep_improvement'] / 10,
                    'cognitive_function': st.session_state.user_data['cognitive_function'] / 10
                }

                recommendations = recommend_meals(
                    model, df, cliques, scaler, user_profile, mental_cols, config, top_n=num_recommendations
                )

            st.success(f"✅ Found {len(recommendations)} perfect meal combinations tailored for you!")

            st.markdown("---")
            st.markdown("## 🍽️ Your Personalized Meal Recommendations")

            for i, rec in enumerate(recommendations, 1):
                st.markdown(f"""
                <div class="meal-card">
                    <h3>Meal #{i} <span class="score-badge">Match Score: {rec['score'] * 100:.0f}%</span></h3>
                </div>
                """, unsafe_allow_html=True)

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown("**🥘 Meal Components:**")
                    for food in rec['foods']:
                        st.markdown(
                            f"• **{food['name']}** ({food['category']}) - {food['calories']:.0f} cal, {food['protein']:.1f}g protein")

                with col2:
                    st.metric("Total Calories", f"{rec['total_calories']:.0f}")
                    st.markdown(f"**🏷️ Categories:**")
                    st.markdown(f"{', '.join(rec['categories'])}")

                st.markdown("---")

            # Helpful tips
            st.markdown("""
            <div class="info-box">
                <h3>💡 Tips for Best Results</h3>
                <ul>
                    <li>Try different combinations to keep meals interesting</li>
                    <li>Adjust portion sizes based on your activity level</li>
                    <li>Stay hydrated throughout the day</li>
                    <li>Combine with regular exercise for optimal mental health</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p style="color: #333; font-weight: 600;">🧠 AI-Powered Nutrition for Mental Wellness</p>
    <p style="color: #666;"><small>⚠️ This is a recommendation tool. Please consult healthcare professionals for medical advice.</small></p>
</div>
""", unsafe_allow_html=True)