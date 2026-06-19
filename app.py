import streamlit as st
import pandas as pd
import joblib

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Lung Cancer Risk Prediction",
    layout="wide"
)

st.title("🫁 Lung Cancer Risk Prediction System")

# ---------------- Load Model & Scaler ----------------
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

# ---------------- Input Form ----------------
st.header("Patient Health Information")

col1, col2, col3, col4 = st.columns(4)

with col1:
    age = st.number_input("Age", 1, 120, 40)
    gender = st.selectbox("Gender (0=Female, 1=Male)", [0, 1])
    education_years = st.slider("Education Years", 0, 25, 12)
    income_level = st.slider("Income Level (1–10)", 1, 10, 5)
    smoker = st.selectbox("Smoker", [0, 1])
    smoking_years = st.slider("Smoking Years", 0, 60, 10)
    cigarettes_per_day = st.slider("Cigarettes per Day", 0, 60, 5)

with col2:
    pack_years = st.number_input("Pack Years", 0.0, 200.0, 10.0)
    passive_smoking = st.selectbox("Passive Smoking", [0, 1])
    air_pollution_index = st.slider("Air Pollution Index (0–10)", 0, 10, 3)
    occupational_exposure = st.selectbox("Occupational Exposure", [0, 1])
    radon_exposure = st.selectbox("Radon Exposure", [0, 1])
    family_history_cancer = st.selectbox("Family History of Cancer", [0, 1])
    copd = st.selectbox("COPD", [0, 1])

with col3:
    asthma = st.selectbox("Asthma", [0, 1])
    previous_tb = st.selectbox("Previous TB", [0, 1])
    chronic_cough = st.selectbox("Chronic Cough", [0, 1])
    chest_pain = st.selectbox("Chest Pain", [0, 1])
    shortness_of_breath = st.selectbox("Shortness of Breath", [0, 1])
    fatigue = st.selectbox("Fatigue", [0, 1])
    bmi = st.number_input("BMI", 10.0, 50.0, 22.0)
    oxygen_saturation = st.slider("Oxygen Saturation (%)", 70, 100, 97)

with col4:
    fev1_x10 = st.number_input("FEV1 ×10", 5.0, 50.0, 30.0)
    crp_level = st.number_input("CRP Level", 0.0, 100.0, 5.0)
    xray_abnormal = st.selectbox("X-Ray Abnormal", [0, 1])
    exercise_hours_per_week = st.slider("Exercise (hrs/week)", 0, 20, 3)
    diet_quality = st.slider("Diet Quality (1–10)", 1, 10, 6)
    alcohol_units_per_week = st.slider("Alcohol Units / Week", 0, 30, 3)
    healthcare_access = st.selectbox("Healthcare Access (0=Poor, 1=Good)", [0, 1])

# ---------------- Create DataFrame (EXACT ORDER) ----------------
input_df = pd.DataFrame([[
    age,
    gender,
    education_years,
    income_level,
    smoker,
    smoking_years,
    cigarettes_per_day,
    pack_years,
    passive_smoking,
    air_pollution_index,
    occupational_exposure,
    radon_exposure,
    family_history_cancer,
    copd,
    asthma,
    previous_tb,
    chronic_cough,
    chest_pain,
    shortness_of_breath,
    fatigue,
    bmi,
    oxygen_saturation,
    fev1_x10,
    crp_level,
    xray_abnormal,
    exercise_hours_per_week,
    diet_quality,
    alcohol_units_per_week,
    healthcare_access
]], columns=[
    "age",
    "gender",
    "education_years",
    "income_level",
    "smoker",
    "smoking_years",
    "cigarettes_per_day",
    "pack_years",
    "passive_smoking",
    "air_pollution_index",
    "occupational_exposure",
    "radon_exposure",
    "family_history_cancer",
    "copd",
    "asthma",
    "previous_tb",
    "chronic_cough",
    "chest_pain",
    "shortness_of_breath",
    "fatigue",
    "bmi",
    "oxygen_saturation",
    "fev1_x10",
    "crp_level",
    "xray_abnormal",
    "exercise_hours_per_week",
    "diet_quality",
    "alcohol_units_per_week",
    "healthcare_access"
])

# ---------------- Prediction ----------------
if st.button("Predict Lung Cancer Risk"):
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled).max()

    if prediction == 1:
        st.error(f"⚠️ High Lung Cancer Risk (Confidence: {probability:.2f})")
    else:
        st.success(f"✅ Low Lung Cancer Risk (Confidence: {probability:.2f})")
