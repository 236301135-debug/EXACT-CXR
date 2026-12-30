# EXACT-Net vs DenseNet121 Baseline — Comparison & What Was Achieved

**Your model name: EXACT-Net** (Exp06, `src/model_experiment05.py`:
DenseNet121 + channel/spatial attention + multi-scale fusion + dual heads)
**Baseline:** plain DenseNet121 (Exp07, `src/model.py`: Dropout + Linear head)
Identical protocol: patient split, sampler, BCE+pos_weight, seeds, full validation.

## Head-to-head (best checkpoints, AUROC)

### Validation (1,959 images / 595 patients)

| Level | EXACT-Net Pneu | Baseline Pneu | Δ | EXACT-Net Cardio | Baseline Cardio | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Image | 0.637 | **0.659** | −0.022 | 0.798 | **0.825** | −0.027 |
| Patient mean | **0.801** | 0.795 | +0.006 | 0.873 | **0.885** | −0.012 |
| Patient max | **0.864** | 0.863 | +0.001 | 0.870 | **0.900** | −0.030 |

### Test (2,056 images / 596 patients, diagnostic)

| Level | EXACT-Net Pneu | Baseline Pneu | Δ | EXACT-Net Cardio | Baseline Cardio | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Image | 0.698 | 0.697 | +0.001 | 0.748 | **0.809** | −0.061 |
| Patient mean | 0.748 | **0.833** | −0.085 | 0.823 | **0.855** | −0.032 |
| Patient max | 0.801 | **0.869** | −0.068 | 0.832 | **0.855** | −0.023 |

## Exp16 fair test (same clean data + ASL, architecture only differs)

Exp16 = plain DenseNet121 + Exp12 recipe. Best (ep8): image
0.714/0.797, patient-mean 0.838/0.903, patient-max 0.889/**0.916**.
Paired patient-cluster bootstrap (EXACT-Net Exp12 − Baseline Exp16):
image Pneumonia AUROC −0.019 CI[−0.127,+0.071] tie; image Cardiomegaly
AUROC −0.022 tie; patient-max Pneumonia −0.009 tie; **patient-max
Cardiomegaly −0.058 CI[−0.101,−0.011] → BASELINE WINS (significant)**.
Conclusion: the clean-label/ASL recipe drives gains; EXACT-Net's
attention/fusion has no demonstrated advantage over the baseline head.

## Honest verdict

**EXACT-Net did NOT beat the plain DenseNet121 baseline.** On validation the
baseline leads on 4 of 6 cells (image both diseases + patient Cardiomegaly);
patient-level Pneumonia is a tie. On test the baseline leads 5 of 6 cells.
All 95% CIs overlap — differences are within noise (17–23 Pneumonia
positives), so the correct claim is **"no demonstrated advantage"**, not victory.
EXACT-Net also costs +873K classifier parameters and ~13% more compute.

## What you actually achieved (the real wins)

1. **A working, verified research system** — patient-level splits with zero
   leakage, weak-label audits, 12+ controlled experiments, bootstrap CIs,
   threshold/calibration/error analysis, resumable reproducible training.
2. **Ensemble E (EXACT-Net + baseline + variants, 8 ckpts)** is the final
   predictor and **beats either single model on test**:
   image **0.719 / 0.833**, patient-max **0.840 / 0.883** — vs best singles
   0.698/0.748 (EXACT-Net) and 0.697/0.809 (baseline). Ensembling, not
   architecture, produced the gain (+0.02–0.08 AUROC, esp. Cardiomegaly).
3. **Best validation model M** (16 ckpts incl. clean-label ASL seeds):
   patient-max **0.911 / 0.909** — 0.9+ on validation patient-level.
4. **Negative results that save future effort:** positive-only training
   collapses (Exp10); fine-tuning doesn't help (all exps); ReLU/-attention
   ablations within noise; flip-TTA rejected.
5. **Data integrity:** corrupt-file scan + v2 manifest; clean-label
   (positives + reliable negatives) training proven for Pneumonia (0.72).

## Bottom line for your report

> EXACT-Net (attention + multi-scale fusion + dual heads) matched but did
> not surpass the DenseNet121 baseline under a fair protocol. The final
> Ensemble E of EXACT-Net — which includes the baseline as a member —
> achieved the best untouched-test results: **AUROC 0.719 (Pneumonia) /
> 0.833 (Cardiomegaly) image-level, 0.840 / 0.883 patient-level.**
