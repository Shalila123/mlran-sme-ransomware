#!/usr/bin/env python3
"""
Stacking ensemble on the cleaned combined dataset (6,319 samples).
Drops non-numeric columns and handles string values.
Aims for F1 > 0.92.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
from imblearn.over_sampling import SMOTE

# ============================================================================
# CONFIGURATION
# ============================================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ============================================================================
# 1. Load the cleaned dataset
# ============================================================================
print("=" * 60)
print("LOADING CLEANED COMBINED DATASET")
print("=" * 60)

df = pd.read_csv('COMBINED_RANSOMWARE_DATASET/combined_dataset_clean.csv')

# The label is the last column ('target')
X_raw = df.iloc[:, :-1]   # all columns except last
y = df.iloc[:, -1]        # last column

print(f"Original X shape: {X_raw.shape}, y shape: {y.shape}")

# ============================================================================
# 2. Convert features to numeric, drop non-numeric columns
# ============================================================================
print("\nConverting features to numeric...")
# Force conversion, non-convertible become NaN
X_numeric = X_raw.apply(pd.to_numeric, errors='coerce')

# Drop columns that are entirely NaN (all values non-numeric)
X_numeric = X_numeric.dropna(axis=1, how='all')

# Drop rows that have any NaN (if any conversion failed)
X_numeric = X_numeric.dropna(axis=0)

# Align y with the remaining rows
y = y.loc[X_numeric.index]

print(f"After cleaning: X shape: {X_numeric.shape}, y shape: {y.shape}")
print(f"Class distribution:\n{y.value_counts()}")

# ============================================================================
# 3. Train/Test split
# ============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_numeric, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# ============================================================================
# 4. Scale
# ============================================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# 5. SMOTE (balance the training set)
# ============================================================================
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print(f"After SMOTE: Train size: {len(X_train_res)}")

# ============================================================================
# 6. Base models
# ============================================================================
base_models = [
    ('rf', RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_split=2,
        random_state=RANDOM_STATE, n_jobs=-1
    )),
    ('xgb', XGBClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.1,
        random_state=RANDOM_STATE, eval_metric='logloss', use_label_encoder=False
    )),
    ('svm', SVC(
        C=10, gamma='scale', kernel='rbf', probability=True,
        random_state=RANDOM_STATE
    )),
    ('lr', LogisticRegression(C=10, max_iter=1000, random_state=RANDOM_STATE))
]

# ============================================================================
# 7. Stacking with LogisticRegression as meta-learner
# ============================================================================
meta_learner = LogisticRegression(C=10, max_iter=1000, random_state=RANDOM_STATE)

stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_learner,
    cv=5,
    stack_method='predict_proba'
)

# ============================================================================
# 8. Train stacking ensemble
# ============================================================================
print("\nTraining stacking ensemble on cleaned dataset...")
start = time.time()
stacking_clf.fit(X_train_res, y_train_res)
print(f"Training completed in {time.time() - start:.2f} seconds")

# ============================================================================
# 9. Threshold tuning using a validation split (to avoid overfitting)
# ============================================================================
print("\nSelecting optimal threshold using validation split...")

# Split resampled training data into train/val (80/20)
X_train_val, X_val, y_train_val, y_val = train_test_split(
    X_train_res, y_train_res, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train_res
)

# Refit stacking on the reduced training set (this will take some time)
stacking_val = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_learner,
    cv=5,
    stack_method='predict_proba'
)
stacking_val.fit(X_train_val, y_train_val)
y_prob_val = stacking_val.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.70, 0.001)
f1_scores = []
for thresh in thresholds:
    y_pred_t = (y_prob_val >= thresh).astype(int)
    f1_scores.append(f1_score(y_val, y_pred_t))

best_idx = np.argmax(f1_scores)
best_thresh = thresholds[best_idx]
best_f1_val = f1_scores[best_idx]
print(f"Best threshold from validation: {best_thresh:.3f} with F1 = {best_f1_val:.4f}")

# ============================================================================
# 10. Final evaluation on test set
# ============================================================================
y_prob_test = stacking_clf.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_prob_test >= best_thresh).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob_test)

print("\n" + "=" * 60)
print("STACKING ENSEMBLE ON CLEANED DATASET – PERFORMANCE")
print("=" * 60)
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1:        {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"Threshold: {best_thresh:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# ============================================================================
# 11. Visualisations
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Ransomware'])
disp.plot(ax=axes[0, 0], cmap='Blues', values_format='d')
axes[0, 0].set_title('Stacking (Cleaned Dataset)')

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
axes[0, 1].plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.3f})')
axes[0, 1].plot([0, 1], [0, 1], 'k--')
axes[0, 1].set_xlabel('False Positive Rate')
axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].set_title('ROC Curve')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Threshold vs F1
axes[1, 0].plot(thresholds, f1_scores, 'b-')
axes[1, 0].axvline(best_thresh, color='g', linestyle='-', label=f'Best {best_thresh:.3f}')
axes[1, 0].set_xlabel('Threshold')
axes[1, 0].set_ylabel('F1 Score')
axes[1, 0].set_title('F1 vs Threshold (Validation)')
axes[1, 0].legend()
axes[1, 0].grid(True)

# Compare base models vs stacking
base_f1 = {}
for name, model in stacking_clf.named_estimators_.items():
    y_pred_base = model.predict(X_test_scaled)
    base_f1[name] = f1_score(y_test, y_pred_base)

model_names = list(base_f1.keys()) + ['Stacking']
f1_values = list(base_f1.values()) + [f1]
colors = ['skyblue'] * len(base_f1) + ['purple']
axes[1, 1].bar(model_names, f1_values, color=colors)
axes[1, 1].set_ylabel('F1 Score')
axes[1, 1].set_title('F1 Comparison')
axes[1, 1].axhline(y=0.92, color='r', linestyle='--', label='Benchmark (0.92)')
axes[1, 1].legend()
axes[1, 1].grid(axis='y')

plt.tight_layout()
plt.savefig('cleaned_stacking_evaluation.png', dpi=300)
print("\nSaved evaluation figure as 'cleaned_stacking_evaluation.png'")
plt.show()

# ============================================================================
# 12. Save Models
# ============================================================================
joblib.dump(stacking_clf, 'cleaned_stacking_model.pkl')
joblib.dump(scaler, 'cleaned_stacking_scaler.pkl')
joblib.dump(best_thresh, 'cleaned_stacking_threshold.pkl')
print("\nSaved model, scaler, and threshold.")

# ============================================================================
# 13. Summary
# ============================================================================
print("\n" + "=" * 60)
print("SUMMARY – CLEANED DATASET")
print("=" * 60)
print(f"Best F1 achieved: {f1:.4f} (threshold {best_thresh:.3f})")
print(f"Accuracy: {acc:.4f}, Recall: {rec:.4f}, Precision: {prec:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
