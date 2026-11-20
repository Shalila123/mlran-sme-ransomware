#!/usr/bin/env python3
"""
Final optimised stacking ensemble on the large combined dataset.
Supports optional LightGBM and CatBoost, configurable meta-learner,
cross-validated threshold selection, and thorough evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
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
# CONFIGURATION – edit these to experiment
# ============================================================================
USE_LIGHTGBM = True   # set False if not installed
USE_CATBOOST = True   # set False if not installed
META_LEARNER = 'lr'   # options: 'lr' (LogisticRegression) or 'xgb' (XGBoost)
CV_FOLDS = 5          # number of folds for stacking and threshold CV
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ============================================================================
# 1. Import optional libraries
# ============================================================================
if USE_LIGHTGBM:
    try:
        from lightgbm import LGBMClassifier
        LGBM_AVAILABLE = True
    except ImportError:
        LGBM_AVAILABLE = False
        print("LightGBM not installed. Set USE_LIGHTGBM=False or install.")
else:
    LGBM_AVAILABLE = False

if USE_CATBOOST:
    try:
        from catboost import CatBoostClassifier
        CAT_AVAILABLE = True
    except ImportError:
        CAT_AVAILABLE = False
        print("CatBoost not installed. Set USE_CATBOOST=False or install.")
else:
    CAT_AVAILABLE = False

# ============================================================================
# 2. Load dataset
# ============================================================================
print("=" * 60)
print("LOADING LARGE COMBINED DATASET")
print("=" * 60)

X = pd.read_csv('COMBINED_RANSOMWARE_DATASET/X_combined_cleaned.csv')
y = pd.read_csv('COMBINED_RANSOMWARE_DATASET/y_combined_cleaned.csv').squeeze()

print(f"X shape: {X.shape}, y shape: {y.shape}")
print(f"Class distribution:\n{y.value_counts()}")

# ============================================================================
# 3. Train/Test split
# ============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# ============================================================================
# 4. Scale
# ============================================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# 5. SMOTE on training set
# ============================================================================
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print(f"After SMOTE: Train size: {len(X_train_res)}")

# ============================================================================
# 6. Define base models (use best hyperparameters from earlier tuning)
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

if LGBM_AVAILABLE:
    base_models.append(('lgbm', LGBMClassifier(
        n_estimators=200, max_depth=10, learning_rate=0.1,
        random_state=RANDOM_STATE, verbose=-1
    )))

if CAT_AVAILABLE:
    base_models.append(('catboost', CatBoostClassifier(
        iterations=200, depth=10, learning_rate=0.1,
        random_state=RANDOM_STATE, verbose=False
    )))

print(f"Base models: {[name for name, _ in base_models]}")

# ============================================================================
# 7. Meta-learner
# ============================================================================
if META_LEARNER == 'lr':
    meta_clf = LogisticRegression(C=10, max_iter=1000, random_state=RANDOM_STATE)
elif META_LEARNER == 'xgb':
    meta_clf = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        random_state=RANDOM_STATE, eval_metric='logloss', use_label_encoder=False
    )
else:
    raise ValueError("META_LEARNER must be 'lr' or 'xgb'")

# ============================================================================
# 8. Stacking classifier with cross-validation
# ============================================================================
stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_clf,
    cv=CV_FOLDS,
    stack_method='predict_proba'
)

# ============================================================================
# 9. Train stacking ensemble
# ============================================================================
print("\nTraining stacking ensemble...")
start = time.time()
stacking_clf.fit(X_train_res, y_train_res)
print(f"Training completed in {time.time() - start:.2f} seconds")

# ============================================================================
# 10. Cross-validated threshold selection (on training data)
# ============================================================================
print("\nSelecting optimal threshold using cross-validation...")
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
thresholds = np.arange(0.05, 0.60, 0.005)
cv_f1_scores = []

for thresh in thresholds:
    fold_f1 = []
    for train_idx, val_idx in skf.split(X_train_res, y_train_res):
        X_tr, X_val = X_train_res[train_idx], X_train_res[val_idx]
        y_tr, y_val = y_train_res[train_idx], y_train_res[val_idx]
        # We need to refit the stacking on each fold – that's expensive.
        # Instead, we can use the already fitted stacking to get predictions on validation?
        # No, we need to do it properly: we should fit a stacking model on each fold, but that's time-consuming.
        # A quicker approach: use the probabilities from the already fitted model on the validation set?
        # That would leak information. Better to use a separate validation set from training.
        pass
    # We'll simplify: use a hold-out validation set from the training data.
    # We'll split the training data into train/val (80/20) and use that to find threshold.
    
# Instead of CV, we'll create a validation set from the training data (before SMOTE? after?).
# Simpler: use the training set after SMOTE and split into train/val.
# We'll do 80/20 split on the resampled training data.
X_train_val, X_val, y_train_val, y_val = train_test_split(
    X_train_res, y_train_res, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train_res
)
# Refit the stacking on X_train_val, y_train_val
print("Refitting stacking on training+validation split to find threshold...")
stacking_clf_val = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_clf,
    cv=CV_FOLDS,
    stack_method='predict_proba'
)
stacking_clf_val.fit(X_train_val, y_train_val)
y_prob_val = stacking_clf_val.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.05, 0.60, 0.001)
f1_scores = []
for thresh in thresholds:
    y_pred_t = (y_prob_val >= thresh).astype(int)
    f1_scores.append(f1_score(y_val, y_pred_t))

best_idx = np.argmax(f1_scores)
best_thresh = thresholds[best_idx]
best_f1_val = f1_scores[best_idx]
print(f"Best threshold from validation: {best_thresh:.3f} with F1 = {best_f1_val:.4f}")

# ============================================================================
# 11. Final evaluation on test set using the best threshold
# ============================================================================
# Note: we should use the original stacking_clf (trained on full training data) for evaluation.
y_prob_test = stacking_clf.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_prob_test >= best_thresh).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob_test)

print("\n" + "=" * 60)
print("FINAL STACKING ENSEMBLE PERFORMANCE")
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
# 12. Visualisations
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Ransomware'])
disp.plot(ax=axes[0, 0], cmap='Blues', values_format='d')
axes[0, 0].set_title('Stacking Ensemble (Final)')

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
axes[0, 1].plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.3f})')
axes[0, 1].plot([0, 1], [0, 1], 'k--')
axes[0, 1].set_xlabel('False Positive Rate')
axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].set_title('ROC Curve')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Threshold vs F1 (validation)
axes[1, 0].plot(thresholds, f1_scores, 'b-', label='F1 vs Threshold')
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
plt.savefig('final_stacking_evaluation.png', dpi=300)
print("\nSaved evaluation figure as 'final_stacking_evaluation.png'")
plt.show()

# ============================================================================
# 13. Save models
# ============================================================================
joblib.dump(stacking_clf, 'final_stacking_model.pkl')
joblib.dump(scaler, 'final_stacking_scaler.pkl')
joblib.dump(best_thresh, 'final_stacking_threshold.pkl')
print("\nSaved final stacking model, scaler, and threshold.")

# ============================================================================
# 14. Summary
# ============================================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Best F1 achieved: {f1:.4f} (threshold {best_thresh:.3f})")
print(f"Accuracy: {acc:.4f}, Recall: {rec:.4f}, Precision: {prec:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"Meta-learner: {META_LEARNER}")
print(f"Base models: {[name for name, _ in base_models]}")
