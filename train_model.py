"""
train_model.py
Trains a Random Forest classifier on the Sri Lankan poverty dataset,
evaluates it, generates SHAP/feature-importance plots, and saves artefacts.
Run AFTER generate_dataset.py.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pickle, json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA  = Path("data/srilanka_poverty.csv")
PLOTS = Path("plots")
MDL   = Path("models")
PLOTS.mkdir(exist_ok=True)
MDL.mkdir(exist_ok=True)

# ── Load ───────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA, na_filter=False)
print(f"Loaded {len(df)} rows | poverty rate: {df.poverty_status.mean():.1%}")

# ── Preprocessing ──────────────────────────────────────────────────────────────
cat_cols = ["district", "education_level", "employment_status", "housing_type"]
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop("poverty_status", axis=1)
y = df["poverty_status"]
feature_names = list(X.columns)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 70 / 15 / 15 split
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Train ──────────────────────────────────────────────────────────────────────
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# ── Metrics ────────────────────────────────────────────────────────────────────
def metrics(y_true, y_pred, y_prob, label=""):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    auc  = roc_auc_score(y_true, y_prob)
    print(f"\n── {label} ─────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1       : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, roc_auc=auc)

train_prob = rf.predict_proba(X_train)[:, 1]
val_prob   = rf.predict_proba(X_val)[:, 1]
test_prob  = rf.predict_proba(X_test)[:, 1]

m_train = metrics(y_train, rf.predict(X_train), train_prob, "Train")
m_val   = metrics(y_val,   rf.predict(X_val),   val_prob,   "Validation")
m_test  = metrics(y_test,  rf.predict(X_test),  test_prob,  "Test")

cv_scores = cross_val_score(rf, X_scaled, y, cv=5, scoring="roc_auc")
print(f"\n5-Fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

results = {
    "train": m_train, "val": m_val, "test": m_test,
    "cv_auc_mean": float(cv_scores.mean()),
    "cv_auc_std":  float(cv_scores.std())
}
with open(MDL / "metrics.json", "w") as f:
    json.dump(results, f, indent=2)

# ── Plot 1: Confusion Matrix ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, rf.predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Above Poverty", "Below Poverty"],
            yticklabels=["Above Poverty", "Below Poverty"])
ax.set_title("Confusion Matrix (Test Set)", fontsize=14, fontweight="bold")
ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
plt.tight_layout()
plt.savefig(PLOTS / "confusion_matrix.png", dpi=150)
plt.close()
print("Saved: confusion_matrix.png")

# ── Plot 2: ROC Curve ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
fpr, tpr, _ = roc_curve(y_test, test_prob)
auc = roc_auc_score(y_test, test_prob)
ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"RF (AUC = {auc:.3f})")
ax.plot([0,1],[0,1],"k--", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Test Set", fontsize=14, fontweight="bold")
ax.legend(loc="lower right"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS / "roc_curve.png", dpi=150)
plt.close()
print("Saved: roc_curve.png")

# ── Plot 3: Feature Importance ─────────────────────────────────────────────────
importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#2563EB" if i >= len(importances)-3 else "#93C5FD" for i in range(len(importances))]
importances.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Random Forest Feature Importances", fontsize=14, fontweight="bold")
ax.set_xlabel("Mean Decrease in Impurity")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS / "feature_importance.png", dpi=150)
plt.close()
print("Saved: feature_importance.png")

# ── Plot 4: Metrics Comparison Bar Chart ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
x = np.arange(len(metric_keys))
w = 0.25
ax.bar(x - w, [m_train[k] for k in metric_keys], w, label="Train", color="#2563EB")
ax.bar(x,     [m_val[k]   for k in metric_keys], w, label="Validation", color="#10B981")
ax.bar(x + w, [m_test[k]  for k in metric_keys], w, label="Test", color="#F59E0B")
ax.set_xticks(x); ax.set_xticklabels([k.upper() for k in metric_keys])
ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
ax.set_title("Model Performance Metrics Across Splits", fontsize=14, fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3)
for bar in ax.patches:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)
plt.tight_layout()
plt.savefig(PLOTS / "metrics_comparison.png", dpi=150)
plt.close()
print("Saved: metrics_comparison.png")

# ── Plot 5: Class Distribution ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
df_orig = pd.read_csv(DATA)
counts = df_orig["poverty_status"].value_counts()
ax.bar(["Above Poverty Line", "Below Poverty Line"], counts.values,
       color=["#10B981","#EF4444"])
ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Households")
for i, v in enumerate(counts.values):
    ax.text(i, v+20, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS / "class_distribution.png", dpi=150)
plt.close()
print("Saved: class_distribution.png")

# ── Save Model Artefacts ───────────────────────────────────────────────────────
with open(MDL / "random_forest.pkl", "wb") as f:
    pickle.dump(rf, f)
with open(MDL / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(MDL / "encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)
with open(MDL / "feature_names.json", "w") as f:
    json.dump(feature_names, f)

# Save test data for SHAP in Streamlit
X_test_df = pd.DataFrame(X_test, columns=feature_names)
X_test_df.to_csv(MDL / "X_test.csv", index=False)
pd.Series(y_test.values).to_csv(MDL / "y_test.csv", index=False)

print("\n✅ All artefacts saved. Run: streamlit run app.py")
