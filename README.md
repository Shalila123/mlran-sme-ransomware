# MLRan SME Ransomware Detection - Reproducibility Package

Research reproducibility package for the MLRan SME ransomware detection study.

## Reproducibility checklist (supervisor asks)

| # | Artifact | Where |
|---|----------|-------|
| 1 | Code | machine_learning_ransomware_detection_sme.py |
| 2 | SME-feature generator | add_sme(X, seed), part 1 of the pipeline |
| 3 | Threshold settings | tune_threshold(y_true, y_proba), part 2; key "threshold" in outputs_realtime/models/B_LR_compact.json |
| 4 | Split indices | data/README.md - published MLRan RFE split, SHA-256 checksums |
| 5 | Latency harness | stage_latency(fitted_pipe, X, n=1000), part 2 |

## Data

MLRan dataset: https://github.com/faithfulco/mlran (not mirrored here).
Provenance and checksums: data/README.md.

## Run

    pip install -r requirements.txt
    python3 machine_learning_ransomware_detection_sme.py

## Results

- outputs_realtime/results.json
- outputs_realtime/tables/table_metrics_all.csv
- outputs_realtime/outputs_realtime/models/B_LR_compact.json  (33 KB deployment model)
- outputs_realtime/figures/06..18, 20

Environment, seed, and exact commands: docs/REPRODUCIBILITY.md.
