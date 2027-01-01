# ❤️ Heart Disease Prediction Using Machine Learning

**Live demo:** https://heart-disease-prediction-435ewuc3nvmqgh88ueue67.streamlit.app/

A machine learning project that predicts whether a patient is likely to have heart disease,
based on 13 medical features. It compares four classification models and serves the
selected one through a Streamlit web app.

## Features
- Data cleaning and exploratory data analysis
- Four models tuned with GridSearchCV (5-fold cross-validation)
- Web app with a risk gauge, comparison with dataset averages and model performance charts

## Dataset
`heart.csv`, a copy of the UCI Cleveland heart disease data (303 rows).

Cleaning steps:
- Removed 1 duplicate row (302 rows remain)
- Corrected reversed target labels (1 = disease)
- Treated `ca = 4` and `thal = 0` as missing values

## Results (test set of 61 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.852** | **0.880** | **0.786** | **0.830** | **0.925** |
| Neural Network (MLP) | 0.803 | 0.786 | 0.786 | 0.786 | 0.921 |
| Random Forest | 0.770 | 0.792 | 0.679 | 0.731 | 0.883 |
| Decision Tree | 0.770 | 0.818 | 0.643 | 0.720 | 0.782 |

Logistic Regression was selected using cross-validation ROC-AUC (0.913, tied with
Random Forest to three decimals).

### ROC curves
![ROC curves](outputs/roc_curves.png)

### Confusion matrices
![Confusion matrices](outputs/confusion_matrices.png)

### Feature importance
![Feature importance](outputs/feature_importance.png)

The number of major vessels (`ca`) and chest pain type (`cp`) influenced the selected
model the most.

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit

## Project structure
    ├── app.py              # web app
    ├── train.py            # cleaning, EDA, training, evaluation
    ├── heart.csv           # dataset
    ├── model.joblib        # saved model
    ├── requirements.txt    # libraries
    └── outputs/            # results table and charts

## Run locally
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Limitations
The dataset is small and old, and the model has not been clinically validated.
This is a student project for learning purposes and must not be used for medical diagnosis.
