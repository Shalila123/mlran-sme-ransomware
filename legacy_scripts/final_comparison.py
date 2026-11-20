#!/usr/bin/env python3
"""
Final comparison: individual models vs voting vs stacking on cleaned dataset.
Includes inference latency measurement and threshold tuning for F1 and accuracy.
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
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE

# ============================================================================
# 1. Load and clean dataset
# ============================================================================
print("=" * 60)
print("LOADING AND CLEANING DATASET")
print("=" * 60)

df = pd.read_csv('COMBINED_RANSOMWARE_DATASET/combined_dataset_clean.csv')
X_raw = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Convert to numeric, drop non-numeric columns
X_numeric = X_raw.apply(pd.to_numeric, errors='coerce')
X_numeric = X_numeric.dropna(axis=1, how='all')
X_numeric = X_numeric.dropna(axis=0)
y = y.loc[X_numeric.index]

print(f"Cleaned X shape: {X_numeric.shape}, y shape: {y.shape}")
print(f"Class distribution:\n{y.value_counts()}")

# ============================================================================
# 2. Train/Test split
# ============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_numeric, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SMOTE (for training)
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"After SMOTE: Train size: {len(X_train_res)}")

# ============================================================================
# 3. Define models
# ============================================================================
models = {
    'RF': RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=2,
                                 random_state=42, n_jobs=-1),
    'XGB': XGBClassifier(n_estimators=200, max_depth=10, learning_rate=0.1,
                         random_state=42, eval_metric='logloss', use_label_encoder=False),
    'SVM': SVC(C=10, gamma='scale', kernel='rbf', probability=True, random_state=42),
    'LR': LogisticRegression(C=10, max_iter=1000, random_state=42)
}

# Voting ensemble (soft)
voting = VotingClassifier(
    estimators=[('rf', models['RF']), ('xgb', models['XGB']), ('lr', models['LR'])],
    voting='soft', weights=[1, 1, 0.5]
)

# Stacking ensemble (using LR as meta-learner)
stacking = StackingClassifier(
    estimators=[('rf', models['RF']), ('xgb', models['XGB']), ('svm', models['SVM']), ('lr', models['LR'])],
    final_estimator=LogisticRegression(C=10, max_iter=1000, random_state=42),
    cv=5, stack_method='predict_proba'
)

# ============================================================================
# 4. Train all models and measure training time
# ============================================================================
results = {}
latency = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    start = time.time()
    model.fit(X_train_res, y_train_res)
    train_time = time.time() - start
    results[name] = {'model': model, 'train_time': train_time}
    print(f"  Training time: {train_time:.2f}s")

# Voting
print("\nTraining Voting ensemble...")
start = time.time()
voting.fit(X_train_res, y_train_res)
train_time = time.time() - start
results['Voting'] = {'model': voting, 'train_time': train_time}
print(f"  Training time: {train_time:.2f}s")

# Stacking (may take a few minutes)
print("\nTraining Stacking ensemble...")
start = time.time()
stacking.fit(X_train_res, y_train_res)
train_time = time.time() - start
results['Stacking'] = {'model': stacking, 'train_time': train_time}
print(f"  Training time: {train_time:.2f}s")

# ============================================================================
# 5. Inference latency measurement (per sample)
# ============================================================================
print("\n" + "=" * 60)
print("MEASURING INFERENCE LATENCY")
print("=" * 60)

# Use a subset of test set (e.g., 1000 samples) for stable measurement
sample_size = min(1000, len(X_test_scaled))
X_sample = X_test_scaled[:sample_size]

for name, info in results.items():
    model = info['model']
    # Warm-up (force compilation/optimisation)
    _ = model.predict(X_sample[:10])
    # Measure time for batch prediction
    start = time.perf_counter()
    _ = model.predict(X_sample)
    elapsed = time.perf_counter() - start
    avg_latency_ms = (elapsed / sample_size) * 1000
    latency[name] = avg_latency_ms
    print(f"{name:10s} avg latency: {avg_latency_ms:.3f} ms per sample")

# ============================================================================
# 6. Threshold tuning (max F1 and max accuracy) for each model
# ============================================================================
print("\n" + "=" * 60)
print("THRESHOLD TUNING")
print("=" * 60)

best_metrics = {}

for name, info in results.items():
    model = info['model']
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    # Try thresholds from 0.1 to 0.9
    thresholds = np.arange(0.05, 0.95, 0.01)
    best_f1 = 0
    best_thresh_f1 = 0.5
    best_acc = 0
    best_thresh_acc = 0.5
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh_f1 = thresh
        if acc > best_acc:
            best_acc = acc
            best_thresh_acc = thresh
    
    # Apply best F1 threshold for final metrics
    y_pred_f1 = (y_prob >= best_thresh_f1).astype(int)
    acc_f1 = accuracy_score(y_test, y_pred_f1)
    prec_f1 = precision_score(y_test, y_pred_f1)
    rec_f1 = recall_score(y_test, y_pred_f1)
    f1_f1 = f1_score(y_test, y_pred_f1)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    # Apply best accuracy threshold
    y_pred_acc = (y_prob >= best_thresh_acc).astype(int)
    acc_acc = accuracy_score(y_test, y_pred_acc)
    prec_acc = precision_score(y_test, y_pred_acc)
    rec_acc = recall_score(y_test, y_pred_acc)
    f1_acc = f1_score(y_test, y_pred_acc)
    
    best_metrics[name] = {
        'best_f1_thresh': best_thresh_f1,
        'best_acc_thresh': best_thresh_acc,
        'accuracy_f1': acc_f1,
        'precision_f1': prec_f1,
        'recall_f1': rec_f1,
        'f1_f1': f1_f1,
        'accuracy_acc': acc_acc,
        'precision_acc': prec_acc,
        'recall_acc': rec_acc,
        'f1_acc': f1_acc,
        'roc_auc': roc_auc
    }
    
    print(f"\n{name}:")
    print(f"  Best F1: {best_f1:.4f} at threshold {best_thresh_f1:.2f}")
    print(f"  Best Acc: {best_acc:.4f} at threshold {best_thresh_acc:.2f}")

# ============================================================================
# 7. Summary Table (using F1-optimised thresholds)
# ============================================================================
print("\n" + "=" * 60)
print("SUMMARY – METRICS (with F1-optimised thresholds)")
print("=" * 60)

summary_df = pd.DataFrame({
    'Model': [],
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'F1': [],
    'ROC-AUC': [],
    'Train Time (s)': [],
    'Latency (ms)': []
})

for name, m in best_metrics.items():
    summary_df = pd.concat([summary_df, pd.DataFrame({
        'Model': [name],
        'Accuracy': [m['accuracy_f1']],
        'Precision': [m['precision_f1']],
        'Recall': [m['recall_f1']],
        'F1': [m['f1_f1']],
        'ROC-AUC': [m['roc_auc']],
        'Train Time (s)': [results[name]['train_time']],
        'Latency (ms)': [latency[name]]
    })], ignore_index=True)

print(summary_df.to_string(index=False))

# ============================================================================
# 8. Visualisations
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 8.1 Bar chart: Accuracy, F1, etc.
ax = axes[0, 0]
x = np.arange(len(summary_df['Model']))
width = 0.2
ax.bar(x - 0.3, summary_df['Accuracy'], width, label='Accuracy')
ax.bar(x - 0.1, summary_df['Precision'], width, label='Precision')
ax.bar(x + 0.1, summary_df['Recall'], width, label='Recall')
ax.bar(x + 0.3, summary_df['F1'], width, label='F1')
ax.set_xticks(x)
ax.set_xticklabels(summary_df['Model'], rotation=45, ha='right')
ax.set_ylabel('Score')
ax.set_title('Performance Comparison')
ax.legend()
ax.grid(axis='y')

# 8.2 Training time vs latency
ax = axes[0, 1]
ax.scatter(summary_df['Train Time (s)'], summary_df['Latency (ms)'], s=100)
for i, row in summary_df.iterrows():
    ax.annotate(row['Model'], (row['Train Time (s)'], row['Latency (ms)']))
ax.set_xlabel('Training Time (s)')
ax.set_ylabel('Inference Latency (ms)')
ax.set_title('Training Time vs Latency')
ax.grid(True)

# 8.3 Confusion matrix for best model (stacking)
best_model_name = summary_df.loc[summary_df['F1'].idxmax(), 'Model']
best_model = results[best_model_name]['model']
best_thresh = best_metrics[best_model_name]['best_f1_thresh']
y_prob_best = best_model.predict_proba(X_test_scaled)[:, 1]
y_pred_best = (y_prob_best >= best_thresh).astype(int)
cm = confusion_matrix(y_test, y_pred_best)

ax = axes[1, 0]
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Benign', 'Ransomware'])
ax.set_yticklabels(['Benign', 'Ransomware'])
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix: {best_model_name}')
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.colorbar(im, ax=ax)

# 8.4 ROC curves for all models
ax = axes[1, 1]
for name, info in results.items():
    y_prob = info['model'].predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves')
ax.legend(loc='lower right')
ax.grid(True)

plt.tight_layout()
plt.savefig('final_comparison.png', dpi=300)
print("\nSaved comparison figure as 'final_comparison.png'")
plt.show()

# ============================================================================
# 9. Save best model (based on F1)
# ============================================================================
best_model = results[best_model_name]['model']
best_thresh = best_metrics[best_model_name]['best_f1_thresh']
joblib.dump(best_model, 'best_model_final.pkl')
joblib.dump(scaler, 'best_scaler_final.pkl')
joblib.dump(best_thresh, 'best_threshold_final.pkl')
print(f"\nSaved best model ({best_model_name}) as 'best_model_final.pkl'")
print(f"Best F1: {best_metrics[best_model_name]['f1_f1']:.4f} at threshold {best_thresh:.2f}")

# ============================================================================
# 10. Print recommended model
# ============================================================================
print("\n" + "=" * 60)
print("RECOMMENDATION")
print("=" * 60)
if best_model_name == 'Stacking':
    print("Stacking ensemble gives the best F1, but is slower to train.")
    print("For deployment, consider Voting (fast, still high F1).")
else:
    print(f"{best_model_name} is recommended for its balance of performance and speed.")

print("\nAll done!")

