#!/usr/bin/env python3
import json
import time
import warnings
from datetime import datetime
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                             recall_score, roc_auc_score, confusion_matrix,
                             roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 80

SEED = 42
np.random.seed(SEED)
BASE = Path.home() / "mlran_pipeline"
DATA = BASE / "data"
OUT = BASE / "outputs_realtime"
FIG = OUT / "figures"
TAB = OUT / "tables"
MOD = OUT / "models"
for d in (OUT, FIG, TAB, MOD): d.mkdir(parents=True, exist_ok=True)
META = ["sample_id", "sample_type", "family_label", "type_label"]

def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

def _jsonable(obj):
    if isinstance(obj, dict): return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    return obj

def load_data():
    log("Loading MLRan RFE data")
    train_path = next((p for p in [DATA / "MLRan_X_train_RFE.csv", BASE / "MLRan_X_train_RFE.csv"] if p.exists()), None)
    test_path = next((p for p in [DATA / "MLRan_X_test_RFE.csv", BASE / "MLRan_X_test_RFE.csv"] if p.exists()), None)
    if not train_path or not test_path:
        raise FileNotFoundError("Place MLRan_X_{train,test}_RFE.csv in data/ or project root")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    feat = [c for c in train.columns if c not in META]
    log(f"  Train: {train.shape} | Test: {test.shape} | Features: {len(feat)}")
    return train, test, feat

def add_sme(X, seed):
    rng = np.random.default_rng(seed)
    n = len(X); X = X.copy()
    X["SME_CPU_Cores"] = rng.choice([1, 2], n, p=[0.7, 0.3])
    X["SME_RAM_GB"] = rng.choice([2, 4, 8], n, p=[0.5, 0.4, 0.1])
    X["SME_Disk_GB"] = rng.integers(60, 501, n)
    X["SME_Network_Mbps"] = rng.uniform(5.0, 15.0, n)
    X["SME_Network_Stability"] = rng.uniform(0.5, 1.0, n)
    X["SME_Hour"] = rng.integers(7, 21, n)
    X["SME_Day_Of_Week"] = rng.integers(1, 6, n)
    X["SME_User_Activity"] = rng.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3])
    X["SME_Workload_Type"] = rng.choice([0, 1, 2, 3], n, p=[0.3, 0.25, 0.2, 0.25])
    return X

def make_models():
    def lr(): return LogisticRegression(max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=SEED)
    def dt(): return DecisionTreeClassifier(max_depth=6, min_samples_split=10, random_state=SEED)
    def rf(): return RandomForestClassifier(n_estimators=40, max_depth=6, random_state=SEED, n_jobs=1)
    def et(): return ExtraTreesClassifier(n_estimators=40, max_depth=6, random_state=SEED, n_jobs=1)
    def svm(): return SVC(kernel="linear", C=0.5, probability=True, random_state=SEED, cache_size=500)
    def xgb(): return XGBClassifier(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=SEED, eval_metric="logloss", n_jobs=1)
    def gb(): return GradientBoostingClassifier(n_estimators=40, max_depth=3, learning_rate=0.1, random_state=SEED)
    def stack():
        return StackingClassifier(
            estimators=[("xgb", xgb()), ("rf", rf()), ("lr", lr())],
            final_estimator=LogisticRegression(max_iter=500, random_state=SEED),
            cv=3, stack_method="predict_proba", n_jobs=1
        )
    return {"LR": lr, "DecisionTree": dt, "RandomForest": rf, "ExtraTrees": et, "SVM": svm, "XGBoost": xgb, "GradientBoost": gb, "Stacking": stack}

def build_pipeline(clf):
    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTEENN(random_state=SEED)),
        ("clf", clf),
    ])

def tune_threshold(y_true, y_proba):
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        pred = (y_proba >= t).astype(int)
        cm = confusion_matrix(y_true, pred)
        if cm.size < 4: continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1: best_t, best_f1 = float(t), float(f1)
    return best_t

def evaluate(y_true, y_pred, y_proba):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_proba)),
        "fpr": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "fnr": float(fn / (fn + tp) if (fn + tp) else 0.0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def bootstrap_ci(y_true, y_proba, threshold, n=200):
    rng = np.random.default_rng(SEED)
    metrics = {k: [] for k in ("accuracy", "precision", "recall", "f1", "auc")}
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        b_true, b_proba = y_true[idx], y_proba[idx]
        if len(np.unique(b_true)) < 2: continue
        b_pred = (b_proba >= threshold).astype(int)
        metrics["accuracy"].append(accuracy_score(b_true, b_pred))
        metrics["precision"].append(precision_score(b_true, b_pred, zero_division=0))
        metrics["recall"].append(recall_score(b_true, b_pred, zero_division=0))
        metrics["f1"].append(f1_score(b_true, b_pred, zero_division=0))
        metrics["auc"].append(roc_auc_score(b_true, b_proba))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in metrics.items() if len(v) > 0}

def main():
    train_df, test_df, base_feats = load_data()
    y_train = train_df["sample_type"].values
    y_test = test_df["sample_type"].values
    sme_extra = ["SME_CPU_Cores", "SME_RAM_GB", "SME_Disk_GB", "SME_Network_Mbps", "SME_Network_Stability", "SME_Hour", "SME_Day_Of_Week", "SME_User_Activity", "SME_Workload_Type"]
    phases = {"Phase_A": base_feats, "Phase_B": base_feats + sme_extra}
    train_b = add_sme(train_df, SEED)
    test_b = add_sme(test_df, SEED+1)
    models_factory = make_models()
    all_results = {}
    fig_idx = 1
    for p_name, p_feats in phases.items():
        log(f"--- Running {p_name} ---")
        all_results[p_name] = {}
        X_tr = train_df[p_feats].values if p_name == "Phase_A" else train_b[p_feats].values
        X_te = test_df[p_feats].values if p_name == "Phase_A" else test_b[p_feats].values
        for m_name, m_func in models_factory.items():
            log(f" Training {m_name}")
            t0 = time.time()
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
            oof_proba = np.zeros(len(X_tr))
            for tr_idx, va_idx in skf.split(X_tr, y_train):
                pipe = build_pipeline(m_func())
                pipe.fit(X_tr[tr_idx], y_train[tr_idx])
                oof_proba[va_idx] = pipe.predict_proba(X_tr[va_idx])[:, 1]
            best_t = tune_threshold(y_train, oof_proba)
            final_pipe = build_pipeline(m_func())
            final_pipe.fit(X_tr, y_train)
            lat_start = time.time()
            test_proba = final_pipe.predict_proba(X_te)[:, 1]
            avg_lat_ms = ((time.time() - lat_start) / len(X_te)) * 1000
            test_pred = (test_proba >= best_t).astype(int)
            metrics = evaluate(y_test, test_pred, test_proba)
            metrics["optimal_threshold"] = float(best_t)
            metrics["latency_per_sample_ms"] = float(avg_lat_ms)
            metrics["train_time_sec"] = float(time.time() - t0)
            metrics["bootstrap_95_ci"] = bootstrap_ci(y_test, test_proba, best_t)
            all_results[p_name][m_name] = metrics
            joblib.dump(final_pipe, MOD / f"{p_name}_{m_name}.pkl")
            plt.figure(figsize=(5, 4))
            fpr, tpr, _ = roc_curve(y_test, test_proba)
            plt.plot(fpr, tpr, label=f"AUC = {metrics['auc']:.3f}")
            plt.title(f"{p_name} {m_name} ROC")
            plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.tight_layout()
            plt.savefig(FIG / f"fig_{fig_idx}_{p_name}_{m_name}_roc.png"); plt.close(); fig_idx += 1
            plt.figure(figsize=(5, 4))
            p, r, _ = precision_recall_curve(y_test, test_proba)
            plt.plot(r, p, label=f"F1 = {metrics['f1']:.3f}")
            plt.title(f"{p_name} {m_name} PR")
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.tight_layout()
            plt.savefig(FIG / f"fig_{fig_idx}_{p_name}_{m_name}_pr.png"); plt.close(); fig_idx += 1
    with open(OUT / "results_summary.json", "w") as f:
        json.dump(_jsonable(all_results), f, indent=4)
    for p_name in phases:
        pd.DataFrame(all_results[p_name]).T.to_csv(TAB / f"{p_name}_metrics_table.csv")
    log("Pipeline finished successfully. Output assets inside outputs_realtime/")

if __name__ == "__main__":
    main()
