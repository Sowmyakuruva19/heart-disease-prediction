"""Heart disease prediction: cleaning, EDA, training, evaluation.
Run:  python train.py      (heart.csv must be in the same folder)
"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
OUT = "outputs"
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=150)
    plt.close("all")


def load_data(path="heart.csv"):
    df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    # Patients with disease reach a LOWER max heart rate on average.
    # If class 1 has the higher one, the labels are reversed.
    means = df.groupby("target")["thalach"].mean()
    if means[1] > means[0]:
        df["target"] = 1 - df["target"]
        print("Reversed labels detected and fixed: 1 = disease")
    df["ca"] = df["ca"].replace(4, np.nan)
    df["thal"] = df["thal"].replace(0, np.nan)
    return df


def eda(df):
    sns.countplot(x="target", data=df)
    plt.title("0 = No disease, 1 = Disease")
    save("class_balance.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, ["age", "trestbps", "chol", "thalach", "oldpeak"]):
        sns.histplot(data=df, x=col, hue="target", kde=True, ax=ax)
    axes.flat[-1].axis("off")
    save("numeric_features.png")

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.flat, CAT + ["ca"]):
        sns.barplot(data=df, x=col, y="target", errorbar=None, ax=ax)
        ax.set_ylabel("Disease rate")
    save("categorical_features.png")

    plt.figure(figsize=(11, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    save("correlation.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    print("Clean data:", df.shape)
    eda(df)

    X, y = df[NUM + CAT], df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Fitted inside each CV fold, so there is no data leakage
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=2000),
                                {"model__C": [0.01, 0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"model__max_depth": [3, 4, 5, 7],
                           "model__min_samples_leaf": [1, 5, 10]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED),
                          {"model__n_estimators": [100, 300],
                           "model__max_depth": [3, 5, None],
                           "model__min_samples_leaf": [1, 3, 5]}),
        "Neural Network": (MLPClassifier(max_iter=3000, random_state=SEED),
                           {"model__hidden_layer_sizes": [(8,), (16,), (16, 8)],
                            "model__alpha": [0.01, 0.1, 1]}),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, (model, grid) in models.items():
        search = GridSearchCV(Pipeline([("prep", prep), ("model", model)]),
                              grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        fitted[name] = best
        pred = best.predict(X_test)
        prob = best.predict_proba(X_test)[:, 1]
        rows.append({"Model": name,
                     "CV ROC-AUC": search.best_score_,
                     "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred, zero_division=0),
                     "Recall": recall_score(y_test, pred),
                     "F1": f1_score(y_test, pred),
                     "Test ROC-AUC": roc_auc_score(y_test, prob)})
        print(name, "best settings:", search.best_params_)

    results = pd.DataFrame(rows).set_index("Model").round(3)
    print("\n", results.to_string())
    results.to_csv(os.path.join(OUT, "results.csv"))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (name, m) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_estimator(m, X_test, y_test, ax=ax, colorbar=False)
        ax.set_title(name)
    save("confusion_matrices.png")

    ax = plt.figure(figsize=(7, 6)).gca()
    for name, m in fitted.items():
        RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--")
    save("roc_curves.png")

    # Choose by cross-validation, not by test score
    best_name = results["CV ROC-AUC"].idxmax()
    best = fitted[best_name]
    print("\nSelected model:", best_name)

    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                 n_repeats=30, random_state=SEED)
    pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(figsize=(8, 6))
    plt.title(f"Feature importance: {best_name}")
    plt.xlabel("Drop in ROC-AUC when shuffled")
    save("feature_importance.png")

    joblib.dump({"model": best, "name": best_name}, "model.joblib")
    print("Saved model.joblib and charts in", OUT)


if __name__ == "__main__":
    main()
