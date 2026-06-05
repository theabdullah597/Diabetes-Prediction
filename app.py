import streamlit as st
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1.5rem;
}
.main-title {
    font-size: 3.2rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.sub-title {
    font-size: 1rem;
    color: #6b7280;
    margin-bottom: 1.3rem;
}
.card {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 1rem 1rem 0.6rem 1rem;
    background-color: #ffffff08;
}
.small {
    font-size: 0.85rem;
    color: #6b7280;
}
</style>
""", unsafe_allow_html=True)

# =========================
# Load artifacts
# =========================
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error("Could not load best_model.joblib / scaler.joblib. Keep both in same folder as app.py")
    st.exception(e)
    st.stop()

# =========================
# Session state setup
# =========================
default_vals = {
    "pregnancies": 0,
    "glucose": 0,
    "blood_pressure": 0,
    "skin_thickness":0,
    "insulin": 0,
    "bmi": 0,
    "dpf": 0,
    "age": 0
}

sample_vals = {
    "pregnancies": 6.0,
    "glucose": 148.0,
    "blood_pressure": 72.0,
    "skin_thickness": 35.0,
    "insulin": 0.0,
    "bmi": 33.6,
    "dpf": 0.627,
    "age": 50.0
}

for k, v in default_vals.items():
    if k not in st.session_state:
        st.session_state[k] = v

if "history" not in st.session_state:
    st.session_state.history = []

# =========================
# Helper functions (FIXED)
# =========================
def set_sample_data():
    for k, v in sample_vals.items():
        st.session_state[k] = v
    st.rerun()

def reset_data():
    for k, v in default_vals.items():
        st.session_state[k] = v
    st.rerun()

def risk_level(prob):
    if prob < 0.30:
        return "Low"
    elif prob < 0.70:
        return "Medium"
    return "High"

# =========================
# Header
# =========================
st.markdown('<div class="main-title"> Diabetes Risk Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Enter patient clinical values, run prediction, and view risk insights.</div>',
    unsafe_allow_html=True
)

# =========================
# Sidebar
# =========================
with st.sidebar:
    st.header("Controls")
    st.button("Fill Sample Data", on_click=set_sample_data, use_container_width=True)
    st.button("Reset Inputs", on_click=reset_data, use_container_width=True)

    st.markdown("---")
    st.subheader("About")
    st.write("This ML app predicts whether a patient is likely diabetic.")
    st.caption("Output class: 0 = Non-diabetic, 1 = Diabetic")
    st.caption("Educational use only, not a clinical diagnosis.")

# =========================
# Main Layout
# =========================
left_col, right_col = st.columns([1.25, 1], gap="large")

with left_col:
    st.markdown("###Patient Input Form")
    st.markdown('<div class="card">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.number_input("Pregnancies", min_value=0.0, step=1.0, key="pregnancies")
        st.number_input("Glucose", min_value=0.0, max_value=300.0, step=1.0, key="glucose")
        st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, step=1.0, key="blood_pressure")
        st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, step=1.0, key="skin_thickness")

    with c2:
        st.number_input("Insulin", min_value=0.0, max_value=900.0, step=1.0, key="insulin")
        st.number_input("BMI", min_value=0.0, max_value=80.0, step=0.1, key="bmi")
        st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, step=0.001, format="%.3f", key="dpf")
        st.number_input("Age", min_value=1.0, max_value=120.0, step=1.0, key="age")

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<p class="small">Tip: Keep feature order identical to training pipeline.</p>', unsafe_allow_html=True)

    predict_clicked = st.button("Predict Diabetes Risk", use_container_width=True)

with right_col:
    st.markdown("### Health Reference")
    st.info(
        "• Higher Glucose often increases diabetes risk\n"
        "• Higher BMI can increase metabolic risk\n"
        "• Family history (DPF) can affect risk\n"
        "• Age is an important risk factor"
    )

    st.markdown("###Model Status")
    st.success("Model and scaler loaded successfully.")

# =========================
# Prediction
# =========================
if predict_clicked:
    values = [
        st.session_state["pregnancies"],
        st.session_state["glucose"],
        st.session_state["blood_pressure"],
        st.session_state["skin_thickness"],
        st.session_state["insulin"],
        st.session_state["bmi"],
        st.session_state["dpf"],
        st.session_state["age"]
    ]

    sample = np.array([values], dtype=float)

    try:
        scaled = scaler.transform(sample)
        pred = int(model.predict(scaled)[0])

        # probability (if available)
        prob_diabetic = None
        if hasattr(model, "predict_proba"):
            prob_diabetic = float(model.predict_proba(scaled)[0][1])

        st.markdown("---")
        st.subheader("Prediction Result")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Predicted Class", "Diabetic (1)" if pred == 1 else "Non-diabetic (0)")
        with m2:
            if prob_diabetic is not None:
                st.metric("Diabetes Probability", f"{prob_diabetic*100:.2f}%")
            else:
                st.metric("Diabetes Probability", "N/A")
        with m3:
            if prob_diabetic is not None:
                st.metric("Risk Level", risk_level(prob_diabetic))
            else:
                st.metric("Risk Level", "N/A")

        if prob_diabetic is not None:
            st.progress(int(prob_diabetic * 100))

        if pred == 1:
            st.error("The model indicates a higher likelihood of diabetes.")
        else:
            st.success("The model indicates a lower likelihood of diabetes.")

        # Save history
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pregnancies": values[0],
            "glucose": values[1],
            "blood_pressure": values[2],
            "skin_thickness": values[3],
            "insulin": values[4],
            "bmi": values[5],
            "dpf": values[6],
            "age": values[7],
            "prediction": pred,
            "probability_diabetic": round(prob_diabetic, 4) if prob_diabetic is not None else None,
        }
        st.session_state.history.append(row)

        # Download current result
        result_df = pd.DataFrame([row])
        st.download_button(
            label="Download Current Result (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="diabetes_prediction_result.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# =========================
# Prediction history
# =========================
if len(st.session_state.history) > 0:
    st.markdown("---")
    st.subheader("Session Prediction History")
    hist_df = pd.DataFrame(st.session_state.history)
    st.dataframe(hist_df, use_container_width=True)

    st.download_button(
        label="Download Full Session History (CSV)",
        data=hist_df.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_prediction_history.csv",
        mime="text/csv",
        use_container_width=True
    )

st.caption("Disclaimer: This application is for learning/demo purposes only and is not a substitute for professional medical advice.")