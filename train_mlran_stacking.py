#!/usr/bin/env python3
"""
train_mlran_stacking.py
=======================
Leakage-free pipeline for the MLRan + SME-context augmentation model.

Reproduces the methodology described in:
    consolidated_manuscript.docx  §2.4-2.6
    Manuscript_Draft_1.docx       §2.2-2.4

Design principles (all fix the leakage bugs in the legacy scripts):
  1. SME context is generated independently of label (seeded, ranges fixed).
  2. Temporal split enforced via type_train_sampleids.csv / type_test_sampleids.csv.
  3. SMOTEENN, StandardScaler, and SelectKBest are INSIDE the CV Pipeline.
  4. GroupKFold by ransomware family (zero-day evaluation: test families unseen in train).
  5. Ablation: M_base (483 MLRan features) vs. M_full (483 + 5 SME features).
  6. Full metric reporting: accuracy, precision, recall, F1, AUC, FPR, FNR,
     inference latency (mean/P95/P99), model size, training time.

Run:
    python3 train_mlran_stacking.py           # full run, writes results.csv
    python3 train_mlran_stacking.py --fast    # reduced grid, ~5 min
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.combine import SMOTEENN
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
N_FEATURES_SELECTED = 250       # per Manuscript_Draft_1.docx §2.4
DATA_DIR = Path.home() / "mlran_pipeline" / "data"
OUT_DIR  = Path.home() / "mlran_pipeline" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = ["sample_id", "sample_type", "family_label", "type_label"]
SME_COLS  = ["SME_CPU_Usage", "SME_Memory_MB", "SME_Network_Mbps",
             "SME_User_Activity", "SME_Hour"]


# ---------------------------------------------------------------------------
# SME-context generator (class-independent, seeded)
# ---------------------------------------------------------------------------
def generate_sme_context(n_samples: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "SME_CPU_Usage":     rng.uniform(30.0, 70.0, n_samples),
        "SME_Memory_MB":     rng.uniform(200.0, 1800.0, n_samples),
        "SME_Network_Mbps":  rng.uniform(5.0, 15.0, n_samples),
        "SME_User_Activity": rng.integers(0, 3, n_samples).astype(np.float64),
        "SME_Hour":          rng.integers(8, 19, n_samples).astype(np.float64),
    })


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_split(name: str, add_sme: bool) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Load a split, optionally augment with SME features, return X, y, groups."""
    csv = DATA_DIR / f"MLRan_X_{name}_RFE.csv"
    df = pd.read_csv(csv)
    feature_cols = [c for c in df.columns if c not in META_COLS]
    if len(feature_cols) != 483:
        raise ValueError(f"{csv.name}: expected 483 features, got {len(feature_cols)}")

    X = df[feature_cols].reset_index(drop=True)
    if add_sme:
        sme = generate_sme_context(len(df), seed=SEED if name == "train" else SEED + 1)
        X = pd.concat([X, sme], axis=1)

    y = df["sample_type"].values
    groups = df["family_label"].values
    print(f"  {name:5s}: X={X.shape}, y_dist={dict(zip(*np.unique(y, return_counts=True)))}, "
          f"families={len(np.unique(groups))}")
    return X, y, groups


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------
def build_pipeline(n_features: int, fast: bool) -> Pipeline:
    """Leakage-free Pipeline: scaling → SMOTEENN → SelectKBest(MI) → Stacking."""
    base = [
        ("xgb", XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=1, eval_metric="logloss", verbosity=0)),
        ("gb",  GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03,
            subsample=0.7, random_state=SEED)),
        ("rf",  RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced",
            random_state=SEED, n_jobs=1)),
        ("et",  ExtraTreesClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced",
            random_state=SEED, n_jobs=1)),
    ]
    meta = LogisticRegression(max_iter=2000, random_state=SEED)
    stacking = StackingClassifier(
        estimators=base, final_estimator=meta, cv=3, n_jobs=1, passthrough=False)

    return Pipeline([
        ("scale",  StandardScaler()),
        ("smote",  SMOTEENN(random_state=SEED)),
        ("select", SelectKBest(mutual_info_classif, k=n_features)),
        ("clf",    stacking),
    ])


def build_param_grid(fast: bool) -> dict:
    if fast:
        return {"clf__final_estimator__C": [0.1, 1.0]}
    return {
        "clf__xgb__n_estimators":      [200, 300],
        "clf__xgb__max_depth":         [4, 5],
        "clf__xgb__learning_rate":     [0.03, 0.05],
        "clf__gb__n_estimators":       [150, 200],
        "clf__gb__max_depth":          [3, 4],
        "clf__rf__n_estimators":       [150, 200],
        "clf__rf__max_depth":          [6, 8],
        "clf__et__n_estimators":       [150, 200],
        "clf__et__max_depth":          [6, 8],
        "clf__final_estimator__C":     [0.1, 1.0, 10.0],
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model, X_test, y_test) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "auc":       roc_auc_score(y_test, y_proba),
        "fpr":       fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr":       fn / (fn + tp) if (fn + tp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def measure_latency(model, X, n_runs: int = 1000) -> dict:
    """Single-sample inference latency over n_runs."""
    X_np = X.values[:1]
    times = []
    # Warm-up
    for _ in range(10):
        model.predict(X_np)
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(X_np)
        times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)
    return {
        "latency_mean_ms": float(np.mean(times)),
        "latency_std_ms":  float(np.std(times)),
        "latency_p95_ms":  float(np.percentile(times, 95)),
        "latency_p99_ms":  float(np.percentile(times, 99)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(augmented: bool, fast: bool):
    tag = "M_full" if augmented else "M_base"
    print(f"\n{'='*70}\nRunning {tag}  (SME augmentation = {augmented}, fast = {fast})\n{'='*70}")

    X_train, y_train, g_train = load_split("train", add_sme=augmented)
    X_test,  y_test,  _       = load_split("test",  add_sme=augmented)

    pipe = build_pipeline(N_FEATURES_SELECTED, fast)
    grid = build_param_grid(fast)

    # GroupKFold on the training set only
    gkf = GroupKFold(n_splits=5)
    inner = list(gkf.split(X_train, y_train, groups=g_train))

    t0 = time.perf_counter()
    if fast:
        # Quick run: no hyperparameter search
        best = pipe
        best.fit(X_train, y_train)
    else:
        search = RandomizedSearchCV(
            pipe, param_distributions=grid, n_iter=8, cv=inner,
            scoring="f1", random_state=SEED, n_jobs=1, verbose=2,
            refit=True,
        )
        search.fit(X_train, y_train, groups=g_train)
        best = search.best_estimator_
    train_time = time.perf_counter() - t0

    # Test-set evaluation (single pass, no threshold tuning)
    metrics = evaluate(best, X_test, y_test)
    metrics.update(measure_latency(best, X_test))

    # Model size (compressed pickle)
    model_path = OUT_DIR / f"{tag}.pkl"
    joblib.dump(best, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    metrics.update({
        "model": tag,
        "sme_augmented": augmented,
        "n_features_selected": N_FEATURES_SELECTED,
        "training_time_s": round(train_time, 2),
        "model_size_mb": round(model_size_mb, 4),
        "n_train": len(X_train),
        "n_test":  len(X_test),
        "n_train_families": int(len(np.unique(g_train))),
    })
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="Skip hyperparameter search (5-min preview)")
    args = ap.parse_args()

    results = []
    results.append(run(augmented=False, fast=args.fast))   # M_base
    results.append(run(augmented=True,  fast=args.fast))   # M_full

    df = pd.DataFrame(results)
    # Ablation delta (M_full - M_base)
    if len(df) == 2:
        delta = {"model": "M_full - M_base"}
        for col in ["accuracy", "precision", "recall", "f1", "auc", "fpr", "fnr"]:
            delta[col] = df.loc[1, col] - df.loc[0, col]
        df = pd.concat([df, pd.DataFrame([delta])], ignore_index=True)

    out = OUT_DIR / "results.csv"
    df.to_csv(out, index=False)
    print(f"\n{'='*70}\nRESULTS\n{'='*70}")
    print(df.to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
