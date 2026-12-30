# EXACT-CXR — Organized Outputs Index (FINAL, 2026-12-28)

Copy-only organization (originals in `outputs/metrics`, `outputs/checkpoints`,
`src/` etc. are untouched and remain the working paths).

| Folder | Contents | Files |
|---|---|---:|
| `01_performance/` | All `*_metrics.json`: per-experiment validation/test (Exp06–15), ensembles E/G/I/J/K/L/M, TTA, threshold/calibration | 47 |
| `02_graphs/` | Training curves per experiment + ROC/PR, confusion matrices, calibration plots (Ensembles E & I) | 27 |
| `03_testing_data/` | Final test predictions: Ensemble E (official), G/I (posthoc), per-checkpoint test predictions | 21 |
| `04_training_data/` | Split manifests (v1/v2, step13/14/15/17/18), matched manifest, integrity failures, training histories, positive-only manifest | 24 |
| `05_results/` | `FINAL_MODEL.md`, `FINAL_REPORT.md`, `EXPERIMENTS.md`, `README.md`, `UPDATED_AUDIT_REPORT.md`, `BEST_RESULTS_MATRIX.md`, threshold summary | 7 |
| `06_architecture/` | `model.py`, `model_experiment05.py`, `model_experiment08.py`, `training_config.py`, `ARCHITECTURE.md` | 5 |
| `07_other/` | `app.py`, `requirements.txt`, logo (checkpoint/code copies removed 2026-12-23 to free disk; originals in `outputs/checkpoints/` and `src/`) | 3 |

## Final model (official)
- **Predictor:** Ensemble E — `src/final_predictor.py` (8 checkpoints,
  Exp06/07/08/09 best+last; pre-selected on validation).
- **Untouched-test results:** image AUROC Pneumonia 0.719 [0.615, 0.805],
  Cardiomegaly 0.833 [0.773, 0.881]; patient-max 0.840 / 0.883.
- **Best validation ensemble:** M (16 ckpts, patient-max 0.911/0.909) —
  not test-evaluated by design (see FINAL_REPORT for rationale).
- See `05_results/BEST_RESULTS_MATRIX.md` for the complete top summary,
  `05_results/FINAL_REPORT.md` for methods/limitations, and
  `05_results/UPDATED_AUDIT_REPORT.md` for the full change audit.
- Research prototype only — not a clinical diagnostic system.
