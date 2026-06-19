"""
run_pipeline.py
===============
End-to-end driver: EDA -> preprocessing -> features -> training -> eval ->
hyperparameter sweep -> MLflow logging -> save artefacts to results/.

This script mirrors exactly what the notebook (notebooks/legal_classifier.ipynb)
does, cell by cell. It exists so the logic can be tested headlessly; the
notebook is the actual graded deliverable.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import compute_metrics, plot_confusion_matrix, time_fit, time_predict  # noqa: E402
from features import build_bow_vectorizer, build_tfidf_vectorizer, top_terms_per_class  # noqa: E402
from preprocess import preprocess_corpus  # noqa: E402

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 0. Load config
# ---------------------------------------------------------------------------
with open(ROOT / "config.json") as f:
    CONFIG = json.load(f)

SEED = CONFIG["random_seed"]
TEST_SIZE = CONFIG["test_size"]
MAX_FEATURES = CONFIG["max_features"]
LABELS = ["A", "B", "C"]

np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Part 2.1 - EDA
# ---------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "raw" / "legal_notices.csv")
print(df.head(10))

print("\n--- Class distribution ---")
print(df["category"].value_counts())

print("\nTotal samples:", len(df))
print("Null values:\n", df.isnull().sum())

df["notice_length"] = df["notice"].str.split().apply(len)
print("\nAverage notice length (words):", df["notice_length"].mean())

fig, ax = plt.subplots(figsize=(5, 4))
df["category"].value_counts().sort_index().plot(kind="bar", ax=ax, color="#4C72B0")
ax.set_title("Class distribution")
ax.set_xlabel("Category")
ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "class_distribution.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
df["notice_length"].plot(kind="hist", bins=20, ax=ax, color="#55A868")
ax.set_title("Notice length distribution (words)")
ax.set_xlabel("Word count")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "length_histogram.png", dpi=150)
plt.close(fig)

# Data quality note (printed, also goes in the report):
print(
    "\nData quality note: several notices reuse the same company names and "
    "boilerplate legal phrasing (e.g. repeated templates with swapped "
    "amounts/dates), which can make the dataset easier than a real-world "
    "production stream and may inflate measured accuracy."
)

# ---------------------------------------------------------------------------
# Part 2.2 - Preprocessing
# ---------------------------------------------------------------------------
df["clean_notice"] = preprocess_corpus(df["notice"])
print("\nExample cleaned text:\n", df["clean_notice"].iloc[0][:300])

X_text_train, X_text_test, y_train, y_test = train_test_split(
    df["clean_notice"], df["category"],
    test_size=TEST_SIZE, random_state=SEED, stratify=df["category"],
)

# ---------------------------------------------------------------------------
# Part 2.3 - Feature extraction (BoW vs TF-IDF) + top terms
# ---------------------------------------------------------------------------
bow_vec = build_bow_vectorizer(MAX_FEATURES)
X_bow_train = bow_vec.fit_transform(X_text_train)
X_bow_test = bow_vec.transform(X_text_test)

tfidf_vec = build_tfidf_vectorizer(MAX_FEATURES)
X_tfidf_train = tfidf_vec.fit_transform(X_text_train)
X_tfidf_test = tfidf_vec.transform(X_text_test)

print("\n--- Top 20 BoW terms per class (train split) ---")
for label in LABELS:
    print(label, top_terms_per_class(bow_vec, X_bow_train, y_train.values, label, 20)[:10])

print("\n--- Top 20 TF-IDF terms per class (train split) ---")
for label in LABELS:
    print(label, top_terms_per_class(tfidf_vec, X_tfidf_train, y_train.values, label, 20)[:10])

# ---------------------------------------------------------------------------
# Part 3.1 / 3.2 - Train + evaluate 4 combinations
# ---------------------------------------------------------------------------
# Using a local SQLite backend instead of the plain './mlruns' folder store
# because newer MLflow versions put the folder-only store in maintenance
# mode. The actual artefacts (confusion matrix images) still get written
# under mlruns/.
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("legal-notice-classification")

m1cfg = CONFIG["model_1"]
m2cfg = CONFIG["model_2"]

combos = {
    "LogReg_TFIDF": (
        LogisticRegression(C=m1cfg["C"], max_iter=m1cfg["max_iter"], solver=m1cfg["solver"], random_state=SEED),
        X_tfidf_train, X_tfidf_test, "tfidf",
    ),
    "LogReg_BoW": (
        LogisticRegression(C=m1cfg["C"], max_iter=m1cfg["max_iter"], solver=m1cfg["solver"], random_state=SEED),
        X_bow_train, X_bow_test, "bow",
    ),
    "NaiveBayes_BoW": (
        MultinomialNB(alpha=m2cfg["alpha"]),
        X_bow_train, X_bow_test, "bow",
    ),
    "NaiveBayes_TFIDF": (
        MultinomialNB(alpha=m2cfg["alpha"]),
        X_tfidf_train, X_tfidf_test, "tfidf",
    ),
}

results_table = []

for run_name, (model, Xtr, Xte, vec_name) in combos.items():
    with mlflow.start_run(run_name=run_name):
        model, train_time = time_fit(model, Xtr, y_train)
        preds, infer_time = time_predict(model, Xte)
        metrics = compute_metrics(y_test, preds)

        mlflow.log_param("model_type", model.__class__.__name__)
        mlflow.log_param("vectorizer", vec_name)
        mlflow.log_param("random_seed", SEED)
        mlflow.log_param("max_features", MAX_FEATURES)
        if isinstance(model, LogisticRegression):
            mlflow.log_param("C", model.C)
        if isinstance(model, MultinomialNB):
            mlflow.log_param("alpha", model.alpha)

        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("f1_weighted", metrics["f1_weighted"])
        mlflow.log_metric("f1_macro", metrics["f1_macro"])
        mlflow.log_metric("train_time_sec", train_time)
        mlflow.log_metric("inference_time_sec", infer_time)

        cm_path = RESULTS_DIR / f"confusion_matrix_{run_name}.png"
        plot_confusion_matrix(y_test, preds, LABELS, f"Confusion Matrix - {run_name}", cm_path)
        mlflow.log_artifact(str(cm_path))

        row = {"combo": run_name, "train_time_sec": train_time, "infer_time_sec": infer_time}
        row.update(metrics)
        results_table.append(row)
        print(f"{run_name}: acc={metrics['accuracy']:.3f} f1_weighted={metrics['f1_weighted']:.3f}")

results_df = pd.DataFrame(results_table)
results_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
print("\n=== Model comparison table ===")
print(results_df)

best_row = results_df.sort_values("f1_weighted", ascending=False).iloc[0]
print("\nBest combo:", best_row["combo"])

# ---------------------------------------------------------------------------
# Part 3.3 - Hyperparameter experiment (sweep C for Logistic Regression + TF-IDF)
# ---------------------------------------------------------------------------
sweep_cfg = CONFIG["hyperparameter_experiment"]
sweep_rows = []
for C in sweep_cfg["values"]:
    with mlflow.start_run(run_name=f"LogReg_TFIDF_C={C}"):
        model = LogisticRegression(C=C, max_iter=m1cfg["max_iter"], solver=m1cfg["solver"], random_state=SEED)
        model, train_time = time_fit(model, X_tfidf_train, y_train)
        preds, infer_time = time_predict(model, X_tfidf_test)
        metrics = compute_metrics(y_test, preds)

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("vectorizer", "tfidf")
        mlflow.log_param("C", C)
        mlflow.log_param("random_seed", SEED)
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("f1_weighted", metrics["f1_weighted"])
        mlflow.log_metric("f1_macro", metrics["f1_macro"])
        mlflow.log_metric("train_time_sec", train_time)

        sweep_rows.append({"C": C, **metrics})
        print(f"C={C}: f1_weighted={metrics['f1_weighted']:.3f}")

sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(RESULTS_DIR / "hyperparameter_sweep.csv", index=False)
best_C = sweep_df.sort_values("f1_weighted", ascending=False).iloc[0]
print("\nBest C:", best_C["C"], "f1_weighted:", best_C["f1_weighted"])

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(sweep_df["C"], sweep_df["f1_weighted"], marker="o")
ax.set_xscale("log")
ax.set_xlabel("C (log scale)")
ax.set_ylabel("Weighted F1")
ax.set_title("Hyperparameter sweep: C vs F1")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "hyperparameter_sweep.png", dpi=150)
plt.close(fig)

print("\nPipeline finished. Artefacts saved under results/, runs logged to mlruns/.")
