# EXACT-CXR — Experiment Registry

Patient-level split (never image-level): train 2,777 patients / 8,105 images ·
validation 595 / 1,959 · test 596 / 2,056 (test untouched during development).

Validation positives: Pneumonia 17 images / 16 patients · Cardiomegaly 60 / 36.
Prevalence AUPRC baselines — image: 0.0087 / 0.0306; patient: 0.0269 / 0.0605.

## Protocol (identical for Experiments 06–08)

- DenseNet121 pretrained (`DEFAULT` weights), 224×224, batch 8, CPU.
- BCEWithLogitsLoss, pos_weight = [5.92, 3.93] (= sqrt of patient-level
  neg/pos ratios in train; undocumented originally, reverse-engineered).
- Disease-aware patient sampler (multipliers 1/3/4/4; see audit: 91.4% of
  images from pneumonia-positive patients carry label 0).
- AdamW: classifier LR 1e-4, backbone LR 1e-5, weight decay 1e-4.
- Stage 1 frozen-backbone warmup 3 epochs → Stage 2 fine-tune 5 epochs.
- Full validation (1,959 images) every epoch; best checkpoint by val loss.
- Corrected trainer lineage (Experiments 06–08): smoke runs write only
  `*_smoke` files; checkpoints store run_metadata + scheduler state;
  LR logged is the LR used that epoch; early stopping counts only in
  fine-tune stage. Originals (`train.py`, `train_experiment05.py`) untouched.

## Experiments

| ID | Architecture | Trainer | Status |
|---|---|---|---|
| 05 | EXACT-Net v1 | `src/train_experiment05.py` | 1-batch smoke only (original) |
| 06 | EXACT-Net v1 | `src/train_experiment06.py` | Full run in progress (relaunched after server restart) |
| 06-archive | EXACT-Net v1, frozen backbone | (interrupted run, warmup 3/3) | Evaluated — see below |
| 07 | DenseNet121 baseline | `src/train_baseline_exp07.py` | Prepared; smoke passed; full run after 06 |
| 08 | EXACT-Net v1 + ReLU after `norm5` | `src/train_experiment08.py` + `src/model_experiment08.py` | Prepared; smoke passed; run after 07 |

## Frozen-backbone control (06-archive, warmup epoch 3, full validation)

Patient-cluster bootstrap 95% CIs, 1,000 resamples
(`outputs/metrics/experiment_06_archive_warmup3/exactnet_validation_metrics.json`):

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---|---|---|---|
| Image | 0.590 [0.43, 0.74] | 0.018 [0.007, 0.051] | 0.800 [0.75, 0.84] | 0.095 [0.061, 0.161] |
| Patient mean | 0.815 [0.70, 0.91] | 0.127 [0.062, 0.285] | 0.867 [0.82, 0.91] | 0.239 [0.159, 0.367] |
| Patient max | 0.853 [0.75, 0.93] | 0.243 [0.096, 0.494] | 0.872 [0.83, 0.91] | 0.288 [0.186, 0.446] |

Interpretation: cardiomegaly signal is present even with frozen backbone;
image-level pneumonia is not distinguishable from chance (CI includes 0.5)
with only 17 positive images. Patient-level aggregation aligns with the
any-annotation label definition; both aggregations are always reported.

## Experiment 06 full run — completed (early stop epoch 6)

Best-by-val-loss = epoch 3 (warmup, frozen backbone). Fine-tune epochs 4–6
never improved weighted val loss (0.301/0.352/0.356 vs 0.2755) while train
loss fell — overfitting pattern. Full-validation evaluation (1000-resample
patient-cluster bootstrap CIs in `outputs/metrics/experiment_06/*/…json`):

| Checkpoint | Img Pneu AUROC/AUPRC | Img Cardio AUROC/AUPRC | Patient-max Pneu AUROC/AUPRC | Patient-max Cardio AUROC/AUPRC |
|---|---|---|---|---|
| Best (ep3 frozen) | 0.637 / 0.019 | 0.798 / 0.088 | 0.864 / 0.282 | 0.870 / 0.311 |
| Last (ep6 finetuned) | 0.621 / 0.025 | 0.768 / 0.108 | 0.883 / 0.225 | 0.859 / 0.341 |

Conclusion: fine-tuning showed **no clear gain** under the current protocol;
all differences are within bootstrap noise (17 pneumonia-positive val
images). Hypothesis for later phases: backbone LR / weak-label overfitting —
to be tested, not assumed.

## Experiment 07 baseline — completed (early stop epoch 7)

Best = epoch 4 (fine-tune epoch 1). Full validation (CIs in
`outputs/metrics/experiment_07/*/…json`): image Pneumonia AUROC 0.659 /
AUPRC 0.018; image Cardiomegaly 0.825 / 0.117; patient-max Pneumonia
0.863 / 0.218; patient-max Cardiomegaly **0.900** / 0.286. Baseline beats
EXACT-Net v1 (Exp 06) on most image-level metrics — added complexity is
not currently justified by validation performance.

**Ensemble test** (mean of saved validation probabilities, all combos in
`outputs/metrics/ensemble_validation/`): all-four ensemble image
Cardiomegaly AUROC 0.847 / AUPRC 0.148 (vs best single 0.825 / 0.117);
patient-max Cardiomegaly AUPRC 0.393 (vs 0.286). Pneumonia AUROC unchanged
(~0.64–0.66), AUPRC improved to 0.033. Ensemble retained as a candidate
final predictor, pending Exp 08/09 members.

**Flip-TTA test**: Pneumonia image AUROC +0.017 (0.659→0.676) but
Cardiomegaly −0.020 — rejected as a blanket policy.

## Experiment 08 (EXACT-Net + ReLU after norm5) — completed (early stop epoch 6)

Best = epoch 3 (warmup). Full validation: image Pneumonia AUROC 0.630 /
AUPRC 0.018; image Cardiomegaly 0.816 / 0.098; patient-max Pneumonia
0.880 / 0.249; patient-max Cardiomegaly 0.867 / 0.337. Vs Exp 06 (no ReLU):
Cardiomegaly image +0.018 AUROC, Pneumonia −0.007 — within bootstrap noise;
ReLU change is **not proven** beneficial or harmful. Fine-tuning again did
not improve val loss (epochs 4–6: 0.295/0.317/0.335 vs best 0.271).

## Experiment 09 (uncertainty-weighted loss) + final selection

Exp 09 (ambiguous negatives ×0.25): best-by-val-loss = epoch 4; last =
epoch 7 has the strongest single-checkpoint image Pneumonia AUROC (0.708,
95% CI [0.595, 0.807]) and patient-max Cardiomegaly AUPRC (0.446). Epoch 6
(unretained) reached image Pneumonia 0.718 — evidence that weighted-BCE
checkpoint selection misses ranking peaks.

**Final validation ensembles** (`outputs/metrics/ensemble_validation_v2/`):
D (best-per-experiment): image AUROC 0.656 / 0.843 (Pneu/Cardio).
E (all 8 checkpoints): image 0.647 / **0.851**, patient-mean Cardiomegaly
**0.904**, patient-max 0.858 / **0.904**.

**Selection (validation only, before any test run):** final predictor =
ensemble E (equal probability average of the 8 Exp06–09 checkpoints).
Rationale: highest validation image-level composite AUROC (mean of both
diseases 0.749) and best patient-level Cardiomegaly; averaging across
architectures/checkpoints reduces variance given tiny positive counts.
Test set evaluated once, on this predictor only.

## FINAL TEST — Ensemble E (pre-selected on validation, evaluated once)

| Level | Pneumonia AUROC [95% CI] | Pneumonia AUPRC [CI] | Cardiomegaly AUROC [CI] | Cardiomegaly AUPRC [CI] |
|---|---|---|---|---|
| Image (23 pos) | 0.719 [0.615, 0.805] | 0.038 [0.014, 0.085] | 0.833 [0.773, 0.881] | 0.173 [0.102, 0.301] |
| Patient mean (17/36 pos) | 0.816 [0.711, 0.897] | 0.124 [0.062, 0.274] | 0.873 [0.816, 0.919] | 0.293 [0.185, 0.449] |
| Patient max | 0.840 [0.735, 0.926] | 0.189 [0.080, 0.418] | 0.883 [0.827, 0.932] | 0.345 [0.235, 0.530] |

Full details: `FINAL_REPORT.md`; predictions/metrics in
`outputs/metrics/final_test_ensemble/`. Project research cycle complete.

## Experiment 10 — positive-only training (user-requested, running)

Sheet reconciliation (2026-12-22): `data/Pneumonia_Cardiomegaly_filtered_manifest.csv`
has 1,423 rows (Pneumonia 330, Cardiomegaly 1,101, both 8) but only 173 of
its images exist locally in `data/images_001|002`; the other 1,250 files are
absent (0/1,250 found). On the 173 overlapping images, labels match the v2
split sheet exactly (0 mismatches) — same annotation rule, superset sheet.
Trainable positive-only set from local files: **393 train images**
(Pneumonia 97, Cardiomegaly 299, both 3; 232 patients), manifest
`step13_positive_only_train_manifest.csv`. Experiment 10 trains EXACT-Net v1
on these 393 only; validation remains the FULL 1,959-image set (isolated
files `dataset_positive.py`/`dataloaders_positive.py`/`train_experiment10.py`).
Hypothesis: removing ambiguous/other-finding negatives may sharpen disease
features; risk: no normal-image supervision → false positives may rise.
Both outcomes will be reported on full validation.

## Experiment 10 — positive-only training: NEGATIVE result (2026-12-22)

Trained EXACT-Net v1 on the 393 train positives only (Pneumonia 97,
Cardiomegaly 299, both 3); full 1,959-image validation each epoch.
Best checkpoint val loss 1.457 (vs ~0.27 normal training) — model fires on
negatives. Full-validation evaluation (bootstrap CIs):

| Checkpoint | Image AUROC Pneu/Cardio | Patient-max AUROC Pneu/Cardio |
|---|---|---|
| Best (ep5) | 0.617 / 0.568 | 0.836 / 0.709 |
| Last (ep8) | 0.626 / 0.618 | 0.810 / 0.736 |

vs Ensemble E (0.647/0.851 image; 0.858/0.904 patient-max). **Conclusion:
positive-only training is harmful** — without negative supervision the
heads cannot learn disease-vs-normal discrimination (Cardiomegaly collapsed
to near-chance image ranking). The `data/positive_only_550/` folder (550
images: 137 Pneumonia+, 417 Cardiomegaly+, 4 both; train 393/val 77/test 80)
is retained as a dataset artifact and ablation record. The 1,423-row data
sheet cannot be fully materialized locally (1,250 files absent).

## Experiment 11 — positives + 250 reliable negatives, ASL loss, AUROC selection (running)

User-specified: 393 positive train images + **250 best negatives only**
(reliable `NoFinding=1`, one per patient, seed-42 shuffled patients) =
643 train images (Pneumonia prevalence 15.1%, Cardiomegaly 46.5%).
Changes vs Exp 06: Asymmetric Loss (gamma_neg=4, gamma_pos=1, clip=0.05,
no pos_weight) and checkpoint selection by **mean validation AUROC**
instead of weighted BCE loss. Validation remains full 1,959-image set.
Manifest: `step15_positive_plus_250negatives_train_manifest.csv`.

## Experiment 11 results + selection-bug correction (2026-12-22)

First Exp11 run: a leftover line (`best_val_loss = val_loss` after
`best_val_loss = -cur_score`) broke AUROC-based selection — every epoch
"saved best", so best==epoch8 weights. Epoch-8 full-validation eval:
image 0.621/0.740, patient-max 0.877/0.847 (below Ensemble E image
0.647/0.851). Buggy run archived (`experiment_11_archive_buggyselection/`);
trainer fixed (py_compile clean); corrected re-run launched to recover the
true mean-AUROC-best checkpoint (epoch 1 in run 1: mean AUROC 0.678,
image Pneumonia 0.727 — the highest single-epoch Pneumonia image AUROC,
but warmup-only, high variance on 17 positives).

## Experiment 11 corrected run + Ensemble G (2026-12-22)

Corrected re-run (AUROC selection fixed): early stop epoch 6; best =
epoch 3 (mean AUROC 0.708). Full validation: image 0.693/0.724,
patient-max 0.899/0.815. Ensembles adding Exp11 members
(`outputs/metrics/ensemble_validation_exp11/`):
- F (E+exp11best, 9 ckpts): image 0.666/0.849; patient-max 0.888/0.904.
- **G (E+exp11both, 10 ckpts): image 0.663/0.848; patient-mean
  0.843/0.899; patient-max 0.901/0.904** — best validation composite so
  far (mean image AUROC 0.756 vs E 0.749). G is the new validation-selected
  candidate; test untouched (E remains the only test-evaluated predictor
  until a formal re-selection decision).

## Ensemble G final test (POSTHOC re-selection, 2026-12-22)

User-directed fast test evaluation of G (10 ckpts). Test AUROC:
image 0.690/0.823, patient-mean 0.784/0.863, patient-max 0.833/0.876
(CIs in `outputs/metrics/final_test_ensemble_G/`). **G did NOT beat the
pre-selected Ensemble E on test** (E: image 0.719/0.833, patient-max
0.840/0.883) — a textbook validation-overfitting / winner's-curse lesson:
E remains the defensible final predictor; G's higher validation score
(0.901/0.904 patient-max) did not transfer. Exp11 single checkpoints were
weak on test (image Pneumonia 0.673/0.647, Cardiomegaly 0.692/0.645).

## Experiment 12 — positives + ALL reliable negatives, ASL, AUROC selection (running)

393 positive train images + 4,364 reliable (NoFinding) negatives = 4,757
(Pneumonia prev 2.0%, Cardiomegaly 6.3%); Asymmetric Loss; mean-AUROC
selection (fixed trainer, verified). Hypothesis: full reliable-negative
supervision fixes Exp11's Cardiomegaly starvation (250 negs) while keeping
label cleanliness. Manifest: `step14_positive_plus_reliable_negatives_train_manifest.csv`.

## Experiment 12 results + Ensemble I (2026-12-22)

Exp12 (393 pos + 4,364 reliable negs, ASL eps fixed 1e-8→1e-6 after
non-finite crash at ep6; resumed): best = ep2 (mean AUROC 0.735):
image 0.695/0.775, patient-max 0.880/0.857; last (ep6): image
0.646/0.790, patient-max 0.897/0.878. Ensembles
(`ensemble_validation_exp12/`): H (G+exp12best): patient-max
0.902/0.903; **I (G+exp12both, 12 ckpts): image 0.669/0.846 (mean 0.758),
patient-mean 0.860/0.899, patient-max 0.906/0.901** — best validation
composite. Test NOT evaluated for H/I (E remains official; G posthoc
already showed winner's-curse risk).

## Ensemble I final test + thresholds (POSTHOC, 2026-12-22)

User-directed fast completion. Ensemble I test: image 0.705/0.829,
patient-mean 0.798/0.870, patient-max 0.833/0.881 — again **not better
than pre-selected E** (0.719/0.832; 0.840/0.883). Second confirmation of
winner's curse. Ensemble I validation thresholds (patient-max F1-thr:
Pneumonia Sens .750/Spec .914, Cardiomegaly Sens .500/Spec .957; ECE
~0.10–0.14, worse than E) in
`outputs/metrics/validation_threshold_analysis_I/`. E remains final.

## Experiment 13 — seed ensembling, frozen backbone (running)

Rationale: best checkpoints were consistently warmup (frozen) epochs.
Members: seeds {42 (existing Exp06/07 warmup bests), 7, 123} ×
{EXACT-Net v1, DenseNet121 baseline}, warmup-only (3 epochs, fine-tune 0),
full data + standard sampler/BCE. New trainers
`train_seed_exactnet.py` / `train_seed_baseline.py` with `--seed` and
per-seed output isolation (smoke-tested). Evaluation on validation only;
best-seed-ensemble will be compared with E/G/I before any test decision.

## Experiment 13 seed ensembles — results (2026-12-23)

Members (warmup-only bests, full validation): exact_s7 image
0.647/0.735; base_s7 0.583/0.719; exact_s123 0.654/0.812; base_s123
0.595/0.725. Ensembles: J (6 warmup seeds): image mean 0.731,
patient-max 0.861/0.876. K (I12+4 seeds, 16 ckpts): image mean 0.754,
patient-max 0.904/0.894. **Ensemble I remains validation leader**
(patient-max 0.906/0.901, image mean 0.758); K ≈ I within noise.
Test not evaluated for J/K (E official). Seed variance is large
(single-seed image Pneumonia 0.55–0.65) — ensembling stabilizes but
does not create new signal on 17 positives.

## Experiment 14 — clean-label ASL seed ensemble (running)

Exp12 recipe (393 pos + 4,364 reliable negs, ASL eps=1e-6, mean-AUROC
selection) repeated at seeds 7 and 123 (seed 42 = Exp12). Trainer:
`train_exp14_asl.py` with `--seed` + per-seed isolation under
`seed_ensembles_asl/` (smoke-tested). Plan: evaluate members, build
validation ensemble (I + Exp14 members), compare with E/G/I/K before
any test decision. Test untouched.

## Experiment 15 — fresh locked split + clean labels (running, parallel with Exp14)

Fresh patient-level split (seed 2024, disjoint verified):
train 2,777 patients/8,362 imgs, val 595/1,887 (Pneu 19, Cardio 78),
test 596/1,870 (Pneu 23, Cardio 58). Train = positives (374: Pneu 95,
Cardio 281) + reliable negatives (4,489) = 4,863; ambiguous excluded.
ASL loss + mean-AUROC selection (Exp12 trainer lineage, isolated files
`dataset_exp15.py`/`dataloaders_exp15.py`/`train_experiment15.py`).
NOTE: Exp15 is a NEW experiment family — its test patients include
former-train/val patients, so Exp15 test metrics are not comparable as
"untouched" vs the Exp06-12 test; within Exp15, test is evaluated once
after validation selection. Missing 1,250 sheet images still absent
locally; `scripts/build_expanded_dataset.py` ready for Exp16.

## Experiment 14 seed7 + Experiment 15 results (2026-12-28)

Disk incident (0 GB free during parallel runs): Exp14 seed123 `last`
checkpoint truncated/corrupt (13 MB, verified unreadable); its epoch-1
`best` is valid and was used for resume. Disk recovered to 1.66 GB free
after removing only duplicate organized copies (originals intact).

Exp14 seed7 (clean ASL, old split): best ep7 image 0.704/0.784,
patient-max 0.901/0.892; last ep8 image 0.668/0.769, patient-max
0.891/0.884. Exp15 (fresh split, own protocol): best ep5 image
0.724/0.818, patient-max 0.883/0.877; last ep8 image 0.689/0.810,
patient-max 0.856/0.887. Exp15 test NOT evaluated (locked).

## FINAL validation ensembles L/M + Exp14 seed123 (2026-12-28)

Exp14 seed123 (resumed from valid ep1 best after disk incident):
best ep5 image 0.702/0.793, patient-max 0.894/0.865; last ep8 image
0.684/0.773, patient-max 0.891/0.887.
- L (I12+seed7, 14 ckpts): image 0.680/0.847, patient-max 0.909/0.909.
- **M (I12+all Exp14, 16 ckpts): image 0.686/0.845 (mean 0.765),
  patient-mean 0.863/0.913, patient-max 0.911/0.909 — best validation
  composite overall.** Test NOT evaluated for L/M (E official; G/I
  posthoc lesson). Matrix regenerated incl. Exp15 fresh-split section.

## Experiment 15 TEST — fresh split, evaluated once (2026-12-28)

Validation-selected best checkpoint (epoch 5) on Exp15 test
(1,870 images / 596 patients; Pneumonia 23 pos images/17 pos patients,
Cardiomegaly 58/36), bootstrap 1000:
image 0.640/0.802, patient-mean 0.772/0.878, patient-max 0.856/0.886
(CIs in `outputs/metrics/experiment_15/test_best/`). Exp15's own
protocol/family — NOT comparable to the Exp06-12 test claims (different
patient partition). No further Exp15 test evaluation.

## Experiment 16 — baseline+cleanASL fair test (2026-12-28)

Plain DenseNet121 with Exp12 recipe: best ep8 image 0.714/0.797,
patient-max 0.889/0.916. Paired bootstrap vs EXACT-Net Exp12: all ties
except patient-max Cardiomegaly where baseline significantly wins
(−0.058 [−0.101,−0.011]). **Architecture verdict: EXACT-Net modules
provide no demonstrated advantage; recipe (clean labels+ASL) does.**
Ensemble E remains official final predictor.

## Data-integrity incident (2026-12-11)

Full-image scan of all 12,120 manifest images found exactly **1 unreadable
file**: `data/images_001/00000963_011.png` (273,113 bytes; header `a1fb330f…`
is not a PNG signature). It crashed Experiment 06 epoch 5 via PIL
`UnidentifiedImageError`. Handling: original manifest preserved; filtered
**v2 manifest** (`step12_patient_split_manifest_v2.csv`, 12,119 rows; train
8,104 images, patient counts and disjointness unchanged; patient 963 retains
29 other images) is now used by `src/dataset.py` (backup: `dataset_backup.py`).
Audit trail: `outputs/metrics/image_integrity_failures.csv`. The crashed
4-epoch run is archived under `experiment_06_archive_partial4/` (its epoch-4
fine-tune showed image AUROC Pneumonia 0.640 / Cardiomegaly 0.818 despite
worse weighted val loss than warmup).

## Known limitations (all experiments)

- NIH report/NLP-mined weak labels: 0 = not annotated, not confirmed absence.
- Tiny positive counts → wide CIs; best-checkpoint selection is noisy.
- Sampler + pos_weight double-correct imbalance → probabilities miscalibrated;
  calibration not yet assessed. Thresholds must come from validation only.
- CPU timing (batch 8): warmup epoch ≈ 9 min, fine-tune epoch ≈ 24 min incl. validation.
