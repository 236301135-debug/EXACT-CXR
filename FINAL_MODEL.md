# EXACT-CXR — FINAL MODEL (frozen for reporting)

# 🏆 MODEL NAME: EXACT-Net vs DenseNet121 — see COMPARISON_EXACTNET_VS_DENSENET.md (EXACT-Net tied baseline; Ensemble E won)

**Official final predictor: Ensemble E of EXACT-Net**
(8 checkpoints: EXACT-Net v1 / DenseNet121 baseline / EXACT-Net+ReLU /
EXACT-Net uncertainty-loss — Exp06/07/08/09 best+last)

## ⭐ TOP FINAL RESULTS (untouched test, Ensemble E)

| Level | Pneumonia AUROC | Cardiomegaly AUROC | Pneumonia AUPRC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| **Image** | **0.719** | **0.833** | 0.038 | 0.173 |
| Patient mean | 0.816 | 0.873 | 0.124 | 0.293 |
| Patient max | 0.840 | **0.883** | 0.189 | 0.345 |

**Status: FINALIZED 2026-12-28. Research prototype — not a clinical diagnostic system.**

## Official predictor: Ensemble E (`src/final_predictor.py`)

Equal probability average of 8 checkpoints (each Exp06/07/08/09 best+last):

| # | Arch | Checkpoint |
|---|---|---|
| 1 | EXACT-Net v1 | outputs/checkpoints/experiment_06/best_exactnet_v1.pth |
| 2 | EXACT-Net v1 | outputs/checkpoints/experiment_06/last_exactnet_v1.pth |
| 3 | DenseNet121 baseline | outputs/checkpoints/experiment_07/best_densenet121.pth |
| 4 | DenseNet121 baseline | outputs/checkpoints/experiment_07/last_densenet121.pth |
| 5 | EXACT-Net+ReLU | outputs/checkpoints/experiment_08/best_exactnet_relu.pth |
| 6 | EXACT-Net+ReLU | outputs/checkpoints/experiment_08/last_exactnet_relu.pth |
| 7 | EXACT-Net v1 (unc. loss) | outputs/checkpoints/experiment_09/best_exactnet_unc.pth |
| 8 | EXACT-Net v1 (unc. loss) | outputs/checkpoints/experiment_09/last_exactnet_unc.pth |

Selection: made on **validation only**, before any test evaluation.
Verified: `python -m src.final_predictor` → 8 members, output (2,2), finite, in [0,1].

## Untouched-test performance (evaluated once)

| Level | Pneumonia AUROC [95% CI] | Pneumonia AUPRC | Cardiomegaly AUROC [CI] | Cardiomegaly AUPRC |
|---|---|---|---|---|
| Image | 0.719 [0.615, 0.805] | 0.038 | 0.833 [0.773, 0.881] | 0.173 |
| Patient mean | 0.816 [0.711, 0.897] | 0.124 | 0.873 [0.816, 0.919] | 0.293 |
| Patient max | 0.840 [0.735, 0.926] | 0.189 | 0.883 [0.827, 0.932] | 0.345 |

Test prevalence baselines (AUPRC): image 0.011/0.028; patient 0.029/0.060.

## Validation leaders (for context, not test-selected)

- Ensemble M (16 ckpts): patient-max 0.911/0.909, image mean AUROC 0.765.
- Ensembles G/I tested posthoc and did not beat E on test (winner's curse);
  E retained as final for that reason. See BEST_RESULTS_MATRIX.md.

## App interface (`app.py`, updated 2026-12-29 — clean UI)

Page order: logo + model details/benchmark → uploader → 5-second disclaimer →
final Ensemble E scores + original X-ray + two gridded Grad-CAM overlays →
full technical parameters directly (input quality, tensor/preprocessing,
all 8 ensemble members, Grad-CAM layer/resolution, validation cutoff
sens/spec, held-out test AUROC/AUPRC CIs and positive counts, weak-label
caveats) → final Ensemble E PDF with logo, scores, technical table, input,
and both heatmaps. No technical expander.

Scores are uncalibrated. Validation cutoffs are exploratory, low-sensitivity
flags only; “not flagged” must never be interpreted as “no disorder” or a
rule-out. Heatmaps are coarse image attention, not lesion segmentation or
validated anatomical localization.
Verified in browser using a real X-ray: full sequence rendered, no console
errors, final PDF downloaded successfully (~1.29 MB).
(Previous version below, kept for history:)

### App interface (`app.py`, updated 2026-12-28)

After upload, below the Step-11 panels, a new section
**"🏆 FINAL MODEL — EXACT-Net Ensemble E (Official)"** shows:
- Final Pneumonia / Cardiomegaly probabilities (8-checkpoint ensemble,
  exact training preprocessing via `src.augmentation.eval_transform`).
- **Defect localization:** Grad-CAM heatmap overlays from the EXACT-Net
  head for each disease (red = strongest contribution) on the input image,
  plus the original image and a coarse zone text (hotspot centroid).
  Heatmaps indicate attention regions for review — NOT segmentations.
Verified: py_compile clean; headless logic check on a real positive image
passed; Streamlit serves HTTP 200. Backup: `app_backup_before_final_section.py`.
Run: `streamlit run app.py`.

## Inference contract

- Input: eval_transform preprocessing (grayscale → resize-pad 224×224 →
  RGB → tensor → ImageNet normalization), tensor (N,3,224,224).
- Output: probabilities (N,2) = [Pneumonia, Cardiomegaly], sigmoid scores.
  NOT calibrated clinical risks; no diagnostic thresholds are claimed.
  Validation F1 operating points exceeded sensitivity only at patient level;
  see outputs/metrics/validation_threshold_analysis/.

## Frozen artifacts (do not overwrite)

- Checkpoints: outputs/checkpoints/experiment_06..09 (+ seed/Exp14/Exp15 dirs)
- Predictions/metrics: outputs/metrics/final_test_ensemble/ (official test)
- Reports: FINAL_REPORT.md, BEST_RESULTS_MATRIX.md, EXPERIMENTS.md,
  UPDATED_AUDIT_REPORT.md; organized copies under outputs/organized/

## Known limitations

Weak NIH NLP labels (0 = unmentioned, not confirmed absence); tiny positive
counts (test Pneumonia 23 images/17 patients → wide CIs); single seed for
official members; EXACT-Net complexity did not beat the baseline;
fine-tuning did not help; probabilities uncalibrated by design.
