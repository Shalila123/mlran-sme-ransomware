# Reproducibility

## Environment (exact)

| Component | Version / value |
|-----------|-----------------|
| OS | Ubuntu (Python 3.10.12) |
| Python | 3.10.12 |
| CPU | 13th Gen Intel(R) Core(TM) i5-1345U |
| vCPUs | 2 |
| RAM | 3.8 GiB total |
| Hypervisor | VMware (guest) |
| scikit-learn | 1.7.2 |
| xgboost | 3.2.0 |
| imbalanced-learn | 0.14.1 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| joblib | 1.5.3 |
| matplotlib | 3.10.9 |
| seaborn | 0.13.2 |

Latency figures in Section 4.3 (LR mean 0.276 ms) were measured on this
machine with stage_latency(..., n=1000) using time.perf_counter(). Absolute
values will differ on other hardware; relative ordering is stable.

## Data

Two files, 4,880 data rows total (3,905 train + 975 test). Provenance,
checksums, and licence notes in data/README.md. Verify checksums before
running.

## Seed

SEED = 42 is set once in the pipeline and threaded through:

- every model factory (random_state=SEED)
- SMOTEENN(random_state=SEED)
- StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
- the SME-feature generator (add_sme(..., seed); test uses SEED + 1)
- the bootstrap (np.random.default_rng(SEED))

## Exact commands

    cd ~/mlran_pipeline
    pip install -r requirements.txt
    sha256sum data/MLRan_X_train_RFE.csv data/MLRan_X_test_RFE.csv
    python3 -m py_compile machine_learning_ransomware_detection_sme.py
    nohup python3 machine_learning_ransomware_detection_sme.py > rerun_log_$(date +%Y%m%d_%H%M).log 2>&1 &

## Expected outputs

- outputs_realtime/results.json - all metrics, all models, both phases
- outputs_realtime/tables/table_metrics_all.csv
- outputs_realtime/tables/table_ablation.csv
- outputs_realtime/tables/table_windowed_detection.csv
- outputs_realtime/figures/06..18 and fig_1..fig_32 - PNGs
- outputs_realtime/models/B_LR_compact.json - 33 KB deployment artefact

The compact model should be ~33 KB. The B_LR.pkl training artefact will be
~2.6 MB - this is expected (imputer + scaler + SMOTEENN state), and is not
the deployment model.

## What each function answers (supervisor checklist)

| Asked | Function | Location |
|-------|----------|----------|
| Code | whole file | machine_learning_ransomware_detection_sme.py |
| SME-feature generator | add_sme(X, seed) | part 1 |
| Threshold settings | tune_threshold(y_true, y_proba) - grid 0.05-0.95, step 0.01; F1-maximising s.t. FPR<0.05 and FNR<0.05 | part 2 |
| Split indices | Published MLRan RFE split (3,905 / 975), SHA-256 in data/README.md; CV folds via StratifiedKFold(random_state=42) | load_data / main |
| Latency harness | stage_latency(fitted_pipe, X, n=1000) using time.perf_counter() | part 2 |
