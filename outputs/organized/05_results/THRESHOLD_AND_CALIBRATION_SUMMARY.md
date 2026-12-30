# Ensemble E — Threshold, Calibration & Error Analysis (validation-derived)

Method: Ensemble E = mean probability of 8 checkpoints (Exp06/07/08/09 best+last).
All thresholds below were derived on **validation only**. Test rows are the
pre-selected validation thresholds applied once for reporting — no test tuning.

## Validation operating points (image-level)

| Disease | AUROC | Brier | ECE | F1-thr | Sens | Spec | Prec | F1 | TP/FP/FN |
|---|---|---|---|---|---|---|---|---|---|
| Pneumonia | 0.646 | 0.0099 | 0.019 | 0.177 | 0.118 | 0.990 | 0.095 | 0.105 | 2/19/15 |
| Cardiomegaly | 0.851 | 0.0328 | 0.044 | 0.486 | 0.150 | 0.990 | 0.321 | 0.205 | 9/19/51 |

Patient-mean: Pneumonia F1 0.235 (Sens .250, Spec .976); Cardiomegaly F1 0.447 (Sens .528, Spec .946).
Patient-max: Pneumonia F1 0.333 (Sens .375, Spec .976); Cardiomegaly F1 0.468 (Sens .500, Spec .959).

Full alternative operating points (Youden, Sens@Spec>=0.90/0.95, thr=0.5) and
calibration bins are in `ensemble_E_threshold_calibration.json`.

## Interpretation (critical)

- **F1-optimal thresholds are unstable** with 17 validation Pneumonia positives:
  the "optimal" image threshold yields sensitivity 0.118 — it is not a usable
  operating point, only a maximum of a very noisy curve. Do not deploy it.
- Prefer the **Sens@Spec>=0.90** operating points (see JSON) for any screening
  discussion, and always report Sens/Spec/Prec/F1 + counts together.
- **Calibration (ECE):** validation image ECE 0.019 (Pneumonia) / 0.044
  (Cardiomegaly); patient-mean 0.016 / 0.025. Low ECE coexists with poor
  discrimination at image level for Pneumonia — calibration ≠ usefulness.
  Probabilities remain inflated by sampler x pos_weight despite small ECE;
  absolute probabilities must not be read as clinical risks.
- **Error analysis (validation, image @F1-thr):** see JSON
  (`validation_error_analysis_image_at_F1thr`): FN/FP split by NoFinding and
  patient image-count. FN-dominated errors (15/17 Pneumonia positives missed
  at F1-thr) confirm threshold instability rather than a fixable subgroup bug.

## Test (reporting-only application of validation F1 thresholds)

Patient-max: Pneumonia Sens .353 / Spec .974 / F1 .316; Cardiomegaly Sens .583 /
Spec .945 / F1 .477. Image-level test F1 collapses (Pneumonia .045) — further
evidence that image-level F1 thresholds do not transfer; patient-level
aggregation is the more robust reporting level on this weak-label data.

## Files
- `ensemble_E_threshold_calibration.json` — full numbers (also in organized 01_performance/)
- `validation_threshold_calibration.png` — threshold curves + calibration (validation image-level; also in organized 02_graphs/)
