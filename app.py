"""Web page.  Run:  streamlit run app.py   (after python train.py)"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def choose(label, options):
    return options[st.selectbox(label, list(options))]


saved = load_model()

st.title("❤️ Heart Disease Prediction")
st.caption("Student project for learning purposes. This is not a medical diagnosis. "
           "Please consult a doctor about any health concern.")

with st.form("patient"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age (years)", 29, 77, 50)
        sex = choose("Sex", {"Female": 0, "Male": 1})
        cp = choose("Chest pain type", {"Typical angina": 3, "Atypical angina": 1,
                                        "Non-anginal pain": 2, "No symptoms": 0})
        trestbps = st.number_input("Resting blood pressure (mm Hg)", 90, 200, 130)
        chol = st.number_input("Cholesterol (mg/dl)", 120, 570, 240)
        fbs = choose("Fasting blood sugar above 120 mg/dl", {"No": 0, "Yes": 1})
        restecg = choose("Resting ECG", {"Normal": 1, "ST-T abnormality": 2,
                                         "Left ventricular hypertrophy": 0})
    with right:
        thalach = st.number_input("Maximum heart rate", 70, 205, 150)
        exang = choose("Chest pain during exercise", {"No": 0, "Yes": 1})
        oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
        slope = choose("ST slope", {"Upsloping": 2, "Flat": 1, "Downsloping": 0})
        ca = st.selectbox("Major vessels seen (0-3)", [0, 1, 2, 3])
        thal = choose("Thallium test", {"Normal": 2, "Fixed defect": 1,
                                        "Reversible defect": 3})
    submitted = st.form_submit_button("Predict")

if submitted:
    patient = pd.DataFrame([{
        "age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach,
        "oldpeak": oldpeak, "ca": ca, "sex": sex, "cp": cp, "fbs": fbs,
        "restecg": restecg, "exang": exang, "slope": slope, "thal": thal}])
    score = saved["model"].predict_proba(patient)[0, 1]
    if score >= 0.5:
        st.error("The model predicts: heart disease likely")
    else:
        st.success("The model predicts: heart disease unlikely")
    st.metric("Model score", f"{score:.0%}")
    st.progress(float(score))
    st.caption(f"Model used: {saved['name']}. Trained on a small research dataset.")
