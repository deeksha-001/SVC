import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

model = joblib.load("svc_model.pkl")

scaler = joblib.load("scaler.pkl")

st.title("❤️ Heart Disease Prediction using SVC")

st.write(
    "Enter patient details below to predict heart disease."
)

col1, col2 = st.columns(2)

with col1:

    age = st.slider(
        "Age",
        20,
        80,
        40
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "ASY", "TA"]
    )

    resting_bp = st.slider(
        "Resting Blood Pressure",
        80,
        200,
        120
    )

    cholesterol = st.slider(
        "Cholesterol",
        0,
        600,
        200
    )

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120",
        [0,1]
    )

with col2:

    resting_ecg = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"]
    )

    max_hr = st.slider(
        "Maximum Heart Rate",
        60,
        220,
        150
    )

    exercise_angina = st.selectbox(
        "Exercise Angina",
        ["Yes", "No"]
    )

    oldpeak = st.slider(
        "Oldpeak",
        0.0,
        6.0,
        1.0
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"]
    )

sex = 1 if sex == "Male" else 0

cp_map = {
    "ASY": 0,
    "ATA": 1,
    "NAP": 2,
    "TA": 3
}

resting_ecg_map = {
    "LVH": 0,
    "Normal": 1,
    "ST": 2
}

exercise_angina = 1 if exercise_angina == "Yes" else 0

st_slope_map = {
    "Down": 0,
    "Flat": 1,
    "Up": 2
}

input_data = pd.DataFrame({

    "Age": [age],

    "Sex": [sex],

    "ChestPainType": [cp_map[chest_pain]],

    "RestingBP": [resting_bp],

    "Cholesterol": [cholesterol],

    "FastingBS": [fasting_bs],

    "RestingECG": [resting_ecg_map[resting_ecg]],

    "MaxHR": [max_hr],

    "ExerciseAngina": [exercise_angina],

    "Oldpeak": [oldpeak],

    "ST_Slope": [st_slope_map[st_slope]]

})

input_scaled = scaler.transform(input_data)

if st.button("Predict Heart Disease"):

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(
        input_scaled
    )[0]

    if prediction == 1:

        st.error(
            f"⚠️ Heart Disease Detected\n\nConfidence: {probability[1]*100:.2f}%"
        )

    else:

        st.success(
            f"✅ No Heart Disease\n\nConfidence: {probability[0]*100:.2f}%"
        )