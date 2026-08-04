import streamlit as st
import numpy as np
import joblib

# ---------------------------
# Load Model
# ---------------------------
model = joblib.load("heart_disease_model.pkl")  # RandomForestClassifier trained on 13 features

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ---------------------------
# Main Title & Description
# ---------------------------
st.title("❤️ Heart Disease Risk Prediction")
st.markdown("""
This application predicts the **risk of heart disease** based on patient medical data.

⚠️ **Disclaimer:** This tool is for educational purposes only and not a medical diagnosis.
""")

# ---------------------------
# Sidebar Inputs
# ---------------------------
st.sidebar.header("🧑‍⚕️ Patient Information")

# Age
age = st.sidebar.number_input("Age (years)", min_value=1, max_value=120, value=50)

# Sex
sex = st.sidebar.selectbox("Sex", ("Male", "Female"))
sex_val = 1 if sex == "Male" else 0

# Chest Pain Type
cp = st.sidebar.selectbox(
    "Chest Pain Type",
    options=["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
)
cp_map = {"Typical Angina":0,"Atypical Angina":1,"Non-anginal Pain":2,"Asymptomatic":3}
cp_val = cp_map[cp]

# Resting Blood Pressure
trestbps = st.sidebar.number_input("Resting Blood Pressure (mm Hg)", value=120)

# Cholesterol
chol = st.sidebar.number_input("Cholesterol (mg/dl)", value=200)

# Fasting Blood Sugar
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", ("Yes","No"))
fbs_val = 1 if fbs=="Yes" else 0

# Resting ECG
restecg = st.sidebar.selectbox("Resting ECG", ("Normal","ST-T abnormality","Left ventricular hypertrophy"))
restecg_map = {"Normal":0,"ST-T abnormality":1,"Left ventricular hypertrophy":2}
restecg_val = restecg_map[restecg]

# Max Heart Rate Achieved
thalach = st.sidebar.number_input("Max Heart Rate Achieved", value=150)

# Exercise induced angina
exang = st.sidebar.selectbox("Exercise induced angina", ("Yes","No"))
exang_val = 1 if exang=="Yes" else 0

# ST Depression (Oldpeak)
oldpeak = st.sidebar.number_input("ST Depression (Oldpeak)", value=1.0)

# ST Slope
slope = st.sidebar.selectbox("ST slope", ("Upsloping","Flat","Downsloping"))
slope_map = {"Upsloping":0,"Flat":1,"Downsloping":2}
slope_val = slope_map[slope]

# Number of major vessels
ca = st.sidebar.number_input("Number of major vessels (0-3)", min_value=0, max_value=3, value=0)

# Thalassemia
thal = st.sidebar.selectbox("Thalassemia", ("Normal","Fixed defect","Reversible defect"))
thal_map = {"Normal":1,"Fixed defect":2,"Reversible defect":3}
thal_val = thal_map[thal]

# ---------------------------
# Prepare Input for Model
# ---------------------------
input_data = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val, restecg_val,
                        thalach, exang_val, oldpeak, slope_val, ca, thal_val]])

# ---------------------------
# Prediction Button & Output
# ---------------------------
if st.button("🔮 Predict Risk"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ High Risk Detected\n\nRisk Probability: **{probability:.2%}**")
    else:
        st.success(f"✅ Low Risk Detected\n\nRisk Probability: **{probability:.2%}**")
