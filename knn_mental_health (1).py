# =============================================================
# KNN Classification - Mental Health & Fitness Dataset
# =============================================================
# Install dependencies:
#   pip install datasets pandas scikit-learn matplotlib seaborn joblib

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from datasets import load_dataset
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ── Output directory ──────────────────────────────────────────
OUTPUT_DIR = "knn_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================
# 1. LOAD DATASET
# =============================================================
print("=" * 60)
print("STEP 1 — Loading dataset from Hugging Face …")
print("=" * 60)

dataset = load_dataset("ramachaitanya22/mental_health_and_fitness_data")
df = pd.DataFrame(dataset["train"])

print(f"✔  Loaded  {df.shape[0]:,} rows × {df.shape[1]} columns")

# =============================================================
# 2. UNDERSTAND THE HEADERS
# =============================================================
print("\n" + "=" * 60)
print("STEP 2 — Dataset overview")
print("=" * 60)

print("\n▸ Column names & dtypes:")
print(df.dtypes.to_string())

print("\n▸ First 5 rows:")
print(df.head().to_string())

print("\n▸ Missing values per column:")
missing = df.isnull().sum()
print(missing[missing > 0].to_string() if missing.any() else "  None")

print("\n▸ Basic statistics:")
print(df.describe(include="all").T.to_string())

# ── Target column (last column) ───────────────────────────────
TARGET = df.columns[-1]
print(f"\n▸ Target column : '{TARGET}'")
print(f"  Unique classes : {df[TARGET].nunique()}")
print(f"  Class distribution:\n{df[TARGET].value_counts().to_string()}")

# =============================================================
# 3. PRE-PROCESSING
# =============================================================
print("\n" + "=" * 60)
print("STEP 3 — Pre-processing")
print("=" * 60)

# Fill missing values
df = df.fillna(method="ffill").fillna(method="bfill")

# Encode categorical columns
label_encoders = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"  Encoded  '{col}'  →  {le.classes_.tolist()}")

# Features / target split
X = df.drop(columns=[TARGET])
y = df[TARGET]

feature_names = X.columns.tolist()
class_names   = (
    label_encoders[TARGET].classes_.tolist()
    if TARGET in label_encoders
    else [str(c) for c in sorted(y.unique())]
)

print(f"\n  Features : {len(feature_names)}")
print(f"  Classes  : {class_names}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train size : {len(X_train):,}  |  Test size : {len(X_test):,}")

# =============================================================
# 4. FIND OPTIMAL K (elbow method)
# =============================================================
print("\n" + "=" * 60)
print("STEP 4 — Finding optimal K …")
print("=" * 60)

k_range   = range(1, 21)
cv_scores = []

for k in k_range:
    knn_tmp = KNeighborsClassifier(n_neighbors=k)
    scores  = cross_val_score(knn_tmp, X_train, y_train, cv=5, scoring="accuracy")
    cv_scores.append(scores.mean())
    print(f"  k={k:2d}  →  CV accuracy = {scores.mean():.4f}")

best_k = k_range[int(np.argmax(cv_scores))]
print(f"\n  ✔  Best K = {best_k}  (CV accuracy = {max(cv_scores):.4f})")

# =============================================================
# 5. TRAIN MODEL
# =============================================================
print("\n" + "=" * 60)
print(f"STEP 5 — Training KNN  (k={best_k}) …")
print("=" * 60)

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train, y_train)
print("  ✔  Model trained.")

# =============================================================
# 6. EVALUATE
# =============================================================
print("\n" + "=" * 60)
print("STEP 6 — Evaluation")
print("=" * 60)

y_pred  = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n  Test Accuracy : {accuracy * 100:.2f} %")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# =============================================================
# 7. SAVE MODEL & ARTEFACTS
# =============================================================
print("\n" + "=" * 60)
print("STEP 7 — Saving model & artefacts …")
print("=" * 60)

joblib.dump(knn,              os.path.join(OUTPUT_DIR, "knn_model.pkl"))
joblib.dump(scaler,           os.path.join(OUTPUT_DIR, "scaler.pkl"))
joblib.dump(label_encoders,   os.path.join(OUTPUT_DIR, "label_encoders.pkl"))

print(f"  ✔  knn_model.pkl      → {OUTPUT_DIR}/")
print(f"  ✔  scaler.pkl         → {OUTPUT_DIR}/")
print(f"  ✔  label_encoders.pkl → {OUTPUT_DIR}/")

# =============================================================
# 8. DATA VISUALISATION  (saved to one PNG)
# =============================================================
print("\n" + "=" * 60)
print("STEP 8 — Creating visualisations …")
print("=" * 60)

plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = "Set2"

fig = plt.figure(figsize=(20, 18))
fig.suptitle("KNN Classification — Mental Health & Fitness", fontsize=18, fontweight="bold", y=0.98)
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── (A) Class distribution ─────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
class_counts = pd.Series(y).map(dict(enumerate(class_names))).value_counts()
sns.barplot(x=class_counts.values, y=class_counts.index, palette=PALETTE, ax=ax_a)
ax_a.set_title("Class Distribution")
ax_a.set_xlabel("Count")
ax_a.set_ylabel("")

# ── (B) Elbow curve ────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])
ax_b.plot(list(k_range), cv_scores, marker="o", color="steelblue", linewidth=2)
ax_b.axvline(x=best_k, color="red", linestyle="--", label=f"Best k={best_k}")
ax_b.set_title("Elbow Curve — CV Accuracy vs K")
ax_b.set_xlabel("Number of Neighbours (K)")
ax_b.set_ylabel("CV Accuracy")
ax_b.legend()

# ── (C) Confusion matrix ───────────────────────────────────
ax_c = fig.add_subplot(gs[0, 2])
cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax_c, colorbar=False, cmap="Blues")
ax_c.set_title("Confusion Matrix")
plt.setp(ax_c.get_xticklabels(), rotation=30, ha="right", fontsize=8)

# ── (D) Feature correlation heatmap ───────────────────────
ax_d = fig.add_subplot(gs[1, :2])
corr = df[feature_names].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=len(feature_names) <= 12,
    fmt=".2f", cmap="coolwarm", linewidths=0.5,
    ax=ax_d, cbar_kws={"shrink": 0.8}
)
ax_d.set_title("Feature Correlation Heatmap")
plt.setp(ax_d.get_xticklabels(), rotation=45, ha="right", fontsize=8)
plt.setp(ax_d.get_yticklabels(), fontsize=8)

# ── (E) Feature importances via permutation proxy ─────────
ax_e = fig.add_subplot(gs[1, 2])
# Use absolute correlation with target as a simple proxy
feat_importance = df[feature_names].corrwith(df[TARGET]).abs().sort_values(ascending=True)
feat_importance.plot(kind="barh", ax=ax_e, color="mediumpurple")
ax_e.set_title("Feature–Target Correlation\n(abs. value)")
ax_e.set_xlabel("|Pearson r|")

# ── (F) Class-wise accuracy bar ────────────────────────────
ax_f = fig.add_subplot(gs[2, 0])
report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
class_f1 = {cls: report_dict[cls]["f1-score"] for cls in class_names if cls in report_dict}
sns.barplot(x=list(class_f1.keys()), y=list(class_f1.values()), palette=PALETTE, ax=ax_f)
ax_f.set_title("Per-Class F1-Score")
ax_f.set_ylim(0, 1.05)
ax_f.set_ylabel("F1-Score")
plt.setp(ax_f.get_xticklabels(), rotation=20, ha="right", fontsize=8)

# ── (G) Predicted vs Actual distribution ──────────────────
ax_g = fig.add_subplot(gs[2, 1])
pred_series   = pd.Series(y_pred).map(dict(enumerate(class_names)))
actual_series = pd.Series(y_test.values).map(dict(enumerate(class_names)))
compare = pd.DataFrame({"Actual": actual_series.value_counts(), "Predicted": pred_series.value_counts()})
compare.plot(kind="bar", ax=ax_g, colormap=PALETTE, edgecolor="white")
ax_g.set_title("Actual vs Predicted Counts")
ax_g.set_ylabel("Count")
plt.setp(ax_g.get_xticklabels(), rotation=20, ha="right", fontsize=8)
ax_g.legend(fontsize=8)

# ── (H) Top-2 feature scatter coloured by true class ──────
ax_h = fig.add_subplot(gs[2, 2])
top2 = feat_importance.nlargest(2).index.tolist()
if len(top2) >= 2:
    scatter_df = pd.DataFrame(X_scaled, columns=feature_names)
    scatter_df["class"] = y.map(dict(enumerate(class_names)))
    for cls, grp in scatter_df.groupby("class"):
        ax_h.scatter(grp[top2[0]], grp[top2[1]], label=cls, alpha=0.5, s=20)
    ax_h.set_xlabel(top2[0], fontsize=8)
    ax_h.set_ylabel(top2[1], fontsize=8)
    ax_h.set_title(f"Top-2 Features Scatter\n({top2[0]} vs {top2[1]})")
    ax_h.legend(fontsize=7, markerscale=1.5)
else:
    ax_h.text(0.5, 0.5, "Not enough features\nfor scatter plot",
              ha="center", va="center", transform=ax_h.transAxes)

vis_path = os.path.join(OUTPUT_DIR, "knn_visualisations.png")
fig.savefig(vis_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✔  Saved  →  {vis_path}")

# =============================================================
# SUMMARY
# =============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Dataset          : {df.shape[0]:,} samples, {len(feature_names)} features")
print(f"  Target column    : '{TARGET}'")
print(f"  Classes          : {class_names}")
print(f"  Best K           : {best_k}")
print(f"  Test Accuracy    : {accuracy * 100:.2f} %")
print(f"  Saved artefacts  : {OUTPUT_DIR}/")
print("=" * 60)

# =============================================================
# INFERENCE HELPER  (reusable function)
# =============================================================
def predict_new(raw_dict: dict) -> str:
    """
    Predict the class for a single new sample.

    Parameters
    ----------
    raw_dict : dict
        Keys must match the original feature column names.
        Categorical values should be the raw string labels.

    Returns
    -------
    str : predicted class label
    """
    row = pd.DataFrame([raw_dict])
    for col, le in label_encoders.items():
        if col in row.columns:
            row[col] = le.transform(row[col].astype(str))
    row = row[feature_names]          # ensure correct column order
    row_scaled = scaler.transform(row)
    pred = knn.predict(row_scaled)[0]
    if TARGET in label_encoders:
        return label_encoders[TARGET].inverse_transform([pred])[0]
    return str(pred)


# Quick demo with the first test sample (using original df values)
sample_idx    = y_test.index[0]
sample_raw    = df.loc[sample_idx, feature_names].to_dict()
demo_pred     = predict_new(sample_raw)
demo_actual   = (
    label_encoders[TARGET].inverse_transform([y_test.iloc[0]])[0]
    if TARGET in label_encoders
    else str(y_test.iloc[0])
)

print(f"\n  Demo prediction  : {demo_pred}")
print(f"  Actual label     : {demo_actual}")
print("\nDone ✔")
