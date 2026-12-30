# EXACT-CXR — EXACT-Net

Chest X-ray multi-label research system for **Pneumonia** and
**Cardiomegaly** detection built on NIH ChestX-ray14-derived data
(patient-independent splits, weak NLP-mined labels).

🏆 **Final model: Ensemble E** (8 checkpoints: EXACT-Net v1, DenseNet121
baseline, EXACT-Net+ReLU, EXACT-Net uncertainty-loss — Exp06/07/08/09
best+last), selected on validation before any test evaluation.

**Untouched-test results (official):**

| Level | Pneumonia AUROC | Cardiomegaly AUROC | Pneumonia AUPRC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | **0.719** | **0.833** | 0.038 | 0.173 |
| Patient max | 0.840 | **0.883** | 0.189 | 0.345 |

Best validation ensemble M (16 ckpts): patient-max 0.911/0.909.
Full matrices: `BEST_RESULTS_MATRIX.md` · Audit: `UPDATED_AUDIT_REPORT.md` ·
Frozen contract: `FINAL_MODEL.md`.

> Research prototype only — **not** a clinical diagnostic system.
> Labels are weak/report-derived (0 = not annotated, not confirmed absence).

## ▶️ Run locally

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Upload a frontal chest X-ray (PNG/JPG/TIF). The UI order is:
1. Model details and benchmark summary at the top.
2. X-ray uploader.
3. A 5-second research-use disclaimer immediately after upload.
4. Final Ensemble E Pneumonia/Cardiomegaly scores, original X-ray, and two
   Grad-CAM attention heatmaps with coarse image-region labels.
5. Full technical details shown directly below (input quality/preprocessing,
   all ensemble members, Grad-CAM layer/resolution, validation cutoff
   sensitivity/specificity, test metrics/CIs/counts, label limitations).
6. Downloadable branded PDF with logo, final scores, technical table, input,
   and both heatmap overlays.

Heatmaps show coarse 3×3 image-grid model-attention regions, not lesion
segmentations or confirmed anatomical findings. Scores are uncalibrated;
“not flagged” is not a no-disorder classification and must not rule out disease.

## ☁️ Deploy on Streamlit Community Cloud

This repo is ready for [share.streamlit.io](https://share.streamlit.io):

1. Push to GitHub (`main` branch, `app.py` at repo root).
2. New app → select repo/branch → main file `app.py`. Runtime is pinned
   via `runtime.txt` (Python 3.12; matches the current Cloud runtime); deps via `requirements.txt`.
3. Weights-only copies of the 8 final checkpoints live in
   `models_deploy/` (~30 MB each, GitHub-safe) and are loaded
   automatically (full training checkpoints are the local fallback).
4. The final app uses the portable weights-only checkpoints in `models_deploy/`;
   it does not load the legacy Step-11 NumPy/sklearn pickle or initialize the
   old TorchXRayVision model. This avoids the NumPy pickle incompatibility and
   reduces startup memory.

Note: Cloud instances have limited RAM. The final app loads the 8-member
Ensemble E (about 240 MB of checkpoint files) on first upload.

## Project structure

```
app.py                  # Final-only Streamlit UI (scores, attention maps, technical details, PDF)
src/final_predictor.py  # Official Ensemble E inference module
src/model*.py           # DenseNet121 baseline / EXACT-Net v1 / +ReLU
src/train_*.py          # Trainers (Exp06-16 lineage, resume-capable)
src/evaluate*.py        # Evaluators (image + patient, bootstrap CIs)
src/dataset*.py, dataloaders*.py, augmentation.py, training_config.py
models_deploy/          # Weights-only final checkpoints (tracked, ~30MB ea)
outputs/step11_*        # Legacy artifacts retained for research provenance; final app does not load them
outputs/organized/      # Curated reports/results (05_results tracked)
data/                   # Local only (gitignored): images + manifests
FINAL_MODEL.md  BEST_RESULTS_MATRIX.md  FINAL_REPORT.md
EXPERIMENTS.md  UPDATED_AUDIT_REPORT.md  COMPARISON_EXACTNET_VS_DENSENET.md
```

## Key findings (honest)

- EXACT-Net attention/fusion did **not** beat the plain DenseNet121
  baseline (fair paired test, Exp16). Ensembling produced the gain.
- Fine-tuning never beat frozen-backbone warmup checkpoints.
- Positive-only training collapses; clean labels (positives + reliable
  `NoFinding` negatives) + Asymmetric Loss help Pneumonia.
- See `UPDATED_AUDIT_REPORT.md` for the full evidence trail.

## Reproducibility

```powershell
python -m src.final_predictor   # self-test: 8 members, output (2,2)
python -m src.train_experiment06  # example trainer (full protocol)
```

Training data, full checkpoints, and generated metrics are local-only
(gitignored); regenerate with the trainers/evaluators in `src/`.
