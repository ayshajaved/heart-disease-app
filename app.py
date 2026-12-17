"""
Heart Disease Prediction System - Streamlit Web App
----------------------------------------------------
Loads the Support Vector Classifier trained in Heart_Disease_Prediction_System.ipynb
and recreates the same LabelEncoders (fit on the same fixed category lists), so the
predictions match the notebook exactly. Built in the same way as the Titanic app.
"""

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")

MODEL_PATH = Path(__file__).parent / "heart_svc_trained_model.pkl"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def build_label_encoders():
    """Same fixed category lists as Step 5.1 of the notebook."""
    return {
        "Sex": LabelEncoder().fit(["Male", "Female"]),
        "ChestPain": LabelEncoder().fit(["Typical Angina", "Atypical Angina",
                                         "Non-Anginal Pain", "Asymptomatic"]),
        "ExerciseAngina": LabelEncoder().fit(["Yes", "No"]),
        "MajorVessels": LabelEncoder().fit(["Zero", "One", "Two", "Three"]),
    }


model = load_model()
encoders = build_label_encoders()

st.title("❤️ Heart Disease Predictor")
st.markdown(
    """
    A teaching demo built from the **Heart Disease Prediction System** notebook
    (UCI Heart Disease dataset, Cleveland data). Choose a patient's details and the
    trained Support Vector Classifier predicts whether heart disease is present.

    *Model accuracy on held-out test data: **78%**.*
    """
)

st.divider()

col1, col2 = st.columns(2)
with col1:
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type",
                              ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
with col2:
    exercise_angina = st.selectbox("Chest Pain During Exercise (Exercise Angina)", ["No", "Yes"])
    major_vessels = st.selectbox("Number of Major Vessels (0-3)", ["Zero", "One", "Two", "Three"])

if st.button("Predict", type="primary", use_container_width=True):
    user_input = pd.DataFrame({
        "Sex": [sex],
        "ChestPain": [chest_pain],
        "ExerciseAngina": [exercise_angina],
        "MajorVessels": [major_vessels],
    })
    encoded = pd.DataFrame({col: encoders[col].transform(user_input[col]) for col in user_input.columns})

    prediction = model.predict(encoded)[0]

    st.divider()
    if prediction == 1:
        st.error("### HEART DISEASE predicted")
    else:
        st.success("### NO HEART DISEASE predicted")

    with st.expander("See the encoded feature vector sent to the model"):
        st.dataframe(encoded, hide_index=True)

st.divider()
st.caption("For learning purposes only. This is not a medical diagnosis tool.")
