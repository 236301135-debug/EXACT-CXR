# EXACT-CXR — Final Research Report (Experiments 06–09)

## 1. Dataset and protocol

- NIH ChestX-ray14-derived subset: 12,119 readable images (1 corrupt file
  excluded, see EXPERIMENTS.md), 3,968 patients.
- Patient-independent split (verified disjoint): train 2,777 patients /
  8,104 images; validation 595 / 1,959; test 596 / 2,056.
- Targets (weak NLP-mined labels; 0 = not annotated, NOT confirmed absence):
  Pneumonia-positive images: train 97, validation 17, test 23.
  Cardiomegaly-positive images: train 299, validation 60, test 58.
- Identical protocol for Exp 06–09: pretrained DenseNet121, 224×224,
  batch 8, CPU; BCEWithLogitsLoss pos_weight [5.92, 3.93]; disease-aware
  patient sampler (1/3/4/4); AdamW classifier LR 1e-4 / backbone LR 1e-5;
  3-epoch frozen warmup → up to 5-epoch fine-tune; full validation every
  epoch; best checkpoint by validation loss. Final predictor selected on
  validation only, test evaluated once.

## 2. Validation results (image-level AUROC / AUPRC)

| Predictor | Pneumonia | Cardiomegaly |
|---|---|---|
| Exp06 EXACT-Net v1 best (ep3) | 0.637 / 0.019 | 0.798 / 0.088 |
| Exp07 Baseline best (ep4) | 0.659 / 0.018 | 0.825 / 0.117 |
| Exp08 EXACT-Net+ReLU best (ep3) | 0.630 / 0.018 | 0.816 / 0.098 |
| Exp09 uncertainty loss best (ep4) | 0.634 / 0.015 | 0.791 / 0.096 |
| Ensemble E (8 ckpts) | 0.647 / 0.023 | **0.851 / 0.143** |

Patient-level (max): Cardiomegaly AUROC Exp07-best 0.900, Ensemble E 0.904;
Pneumonia: Exp08-last 0.896, Ensemble E 0.858.

## 3. Final test results — Ensemble E (pre-selected on validation)

Test: 2,056 images / 596 patients; Pneumonia 23 pos images / 17 pos patients;
Cardiomegaly 58 / 36. Bootstrap 95% CIs (1,000 patient-cluster resamples).

| Level | Pneumonia AUROC [95% CI] | Pneumonia AUPRC [CI] | Cardiomegaly AUROC [CI] | Cardiomegaly AUPRC [CI] |
|---|---|---|---|---|
| Image | 0.719 [0.615, 0.805] | 0.038 [0.014, 0.085] | 0.833 [0.773, 0.881] | 0.173 [0.102, 0.301] |
| Patient mean | 0.816 [0.711, 0.897] | 0.124 [0.062, 0.274] | 0.873 [0.816, 0.919] | 0.293 [0.185, 0.449] |
| Patient max | 0.840 [0.735, 0.926] | 0.189 [0.080, 0.418] | 0.883 [0.827, 0.932] | 0.345 [0.235, 0.530] |

Prevalence AUPRC baselines (test): image 0.011 / 0.028; patient 0.029 / 0.060.
All point estimates exceed baselines; patient-level CIs are consistently
above chance. Single-checkpoint test images ranged: Pneumonia 0.694–0.755,
Cardiomegaly 0.725–0.809 AUROC.

## 4. Findings

1. **Fine-tuning (backbone LR 1e-5) never improved validation loss** in any
   experiment (all best checkpoints were warmup or fine-tune-epoch-1);
   ranking metrics moved inconsistently within noise. With ≤299 positive
   train images per disease, additional backbone capacity overfits.
2. **Baseline ≥ EXACT-Net v1** on validation for most metrics; attention +
   multi-scale fusion did not demonstrably help. The ReLU-after-norm5 change
   (Exp 08) was within noise.
3. **Uncertainty-weighted loss (Exp 09)** produced the best single-model
   validation Pneumonia ranking (last checkpoint image AUROC 0.708), but
   val-loss selection did not retain it — selection criterion matters.
4. **Ensembling** improved Cardiomegaly (validation image AUROC 0.851 vs
   0.825 best single; test 0.833) and stability, without hurting Pneumonia.
5. **Flip-TTA rejected** (helped Pneumonia +0.017, hurt Cardiomegaly −0.020).

## 5. Limitations (binding)

- Weak report-derived labels: negatives are mostly "unmentioned," not
  verified absence; image-level AUROC/AUPRC are therefore ceilings-limited.
- Tiny positive counts (test Pneumonia: 23 images / 17 patients) → wide CIs;
  differences between experiments are largely not statistically resolvable.
- Probabilities are miscalibrated by design (sampler × pos_weight double
  correction); no clinical thresholds are claimed.
- Single seed (42); CPU-only; no external validation.
- This is a research prototype, **not** a clinical diagnostic system.

## 6. Reproducibility

- Trainer lineage: `src/train_experiment06.py` (corrected; smoke-isolated
  outputs, resume support) → Exp07/08/09 copies; evaluator
  `src/evaluate_exactnet.py` (test split requires `--allow-test`).
- All checkpoints store run_metadata (CLI args, seed, weights).
- Registry and per-experiment metrics: `EXPERIMENTS.md`,
  `outputs/metrics/experiment_0{6,7,8,9}/`, ensemble results in
  `outputs/metrics/ensemble_validation*/` and
  `outputs/metrics/final_test_ensemble/`.
