"""Web page.  Run:  streamlit run app.py   (after python train.py)"""
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#b31237,#ef4765); color:white;
       padding:28px 32px; border-radius:18px; margin-bottom:18px;}
.hero h1 {color:white; margin:0; padding:0; font-size:2rem;}
.hero p {margin:8px 0 0; opacity:.92;}
.heart {display:inline-block; animation:beat 1.2s infinite;}
@keyframes beat {0%,40%,100% {transform:scale(1)} 20% {transform:scale(1.25)}}
.result {text-align:center; border-radius:18px; padding:20px; border:2px solid;}
.result h3 {margin:4px 0;}
.stFormSubmitButton button {width:100%; background:#c81e45; color:white; border:0;
                            border-radius:10px; padding:10px; font-weight:600;}
.stFormSubmitButton button:hover {background:#a3143a; color:white;}
</style>
<div class="hero">
  <h1><span class="heart">❤️</span> Heart Disease Prediction</h1>
  <p>Enter patient details to see what the machine learning model predicts.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_data():
    df = pd.read_csv("heart.csv").drop_duplicates()
    means = df.groupby("target")["thalach"].mean()
    if means[1] > means[0]:              # same label fix as train.py
        df["target"] = 1 - df["target"]
    return df


def choose(label, options):
    return options[st.selectbox(label, list(options))]


def gauge(score, color):
    """Half-circle meter drawn with SVG."""
    return f"""
<svg viewBox="0 0 200 115" width="100%" style="max-width:320px">
  <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#8884" stroke-width="18"
        stroke-linecap="round"/>
  <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="18"
        stroke-linecap="round" pathLength="100" stroke-dasharray="{score * 100:.1f} 200"/>
  <text x="100" y="95" text-anchor="middle" font-size="30" font-weight="700"
        fill="{color}">{score:.0%}</text>
</svg>"""


saved = load_model()

predict_tab, performance_tab, about_tab = st.tabs(
    ["🩺 Predict", "📊 Model performance", "ℹ️ About"])

with predict_tab:
    with st.form("patient"):
        col1, col2, col3 = st.columns(3)
        with col1, st.container(border=True):
            st.subheader("👤 Patient")
            age = st.slider("Age (years)", 29, 77, 50)
            sex = choose("Sex", {"Female": 0, "Male": 1})
            cp = choose("Chest pain type", {"Typical angina": 3, "Atypical angina": 1,
                                            "Non-anginal pain": 2, "No symptoms": 0})
            exang = choose("Chest pain during exercise", {"No": 0, "Yes": 1})
        with col2, st.container(border=True):
            st.subheader("🩸 Vitals")
            trestbps = st.slider("Resting blood pressure (mm Hg)", 90, 200, 130)
            chol = st.slider("Cholesterol (mg/dl)", 120, 570, 240)
            thalach = st.slider("Maximum heart rate", 70, 205, 150)
            fbs = choose("Fasting blood sugar above 120 mg/dl", {"No": 0, "Yes": 1})
        with col3, st.container(border=True):
            st.subheader("📈 Test results")
            restecg = choose("Resting ECG", {"Normal": 1, "ST-T abnormality": 2,
                                             "Left ventricular hypertrophy": 0})
            oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
            slope = choose("ST slope", {"Upsloping": 2, "Flat": 1, "Downsloping": 0})
            ca = st.selectbox("Major vessels seen (0-3)", [0, 1, 2, 3])
            thal = choose("Thallium test", {"Normal": 2, "Fixed defect": 1,
                                            "Reversible defect": 3})
        submitted = st.form_submit_button("❤️ Predict")

    if submitted:
        patient = pd.DataFrame([{
            "age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach,
            "oldpeak": oldpeak, "ca": ca, "sex": sex, "cp": cp, "fbs": fbs,
            "restecg": restecg, "exang": exang, "slope": slope, "thal": thal}])
        score = float(saved["model"].predict_proba(patient)[0, 1])
        likely = score >= 0.5
        color = "#d62246" if likely else "#1f9d63"
        message = "Heart disease likely" if likely else "Heart disease unlikely"

        left, right = st.columns([1, 1.4])
        with left:
            st.markdown(
                f'<div class="result" style="border-color:{color}">{gauge(score, color)}'
                f'<h3 style="color:{color}">{message}</h3>'
                f'<small>Model score from {saved["name"]}</small></div>',
                unsafe_allow_html=True)
        with right:
            st.markdown("**Entered values compared with dataset averages**")
            if os.path.exists("heart.csv"):
                cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
                avg = load_data().groupby("target")[cols].mean()
                table = pd.DataFrame({"Entered": patient.loc[0, cols].astype(float),
                                      "Avg. without disease": avg.loc[0],
                                      "Avg. with disease": avg.loc[1]}).round(1)
                table.index = ["Age", "Blood pressure", "Cholesterol",
                               "Max heart rate", "Oldpeak"]
                st.dataframe(table)
            else:
                st.info("Add heart.csv to the project to see this comparison.")

with performance_tab:
    if os.path.exists("outputs/results.csv"):
        results = pd.read_csv("outputs/results.csv").set_index("Model")
        st.dataframe(results)
        st.bar_chart(results[["Accuracy", "Recall", "Test ROC-AUC"]], stack=False)
    for title, file in [("ROC curves", "roc_curves.png"),
                        ("Confusion matrices", "confusion_matrices.png"),
                        ("Feature importance", "feature_importance.png")]:
        if os.path.exists(f"outputs/{file}"):
            st.subheader(title)
            st.image(f"outputs/{file}")

with about_tab:
    st.write("This project compares Logistic Regression, Decision Tree, Random Forest "
             "and a Neural Network on a heart disease dataset of about 300 patients.")

st.warning("Student project for learning purposes. This is not a medical diagnosis. "
           "Please consult a doctor about any health concern.")
