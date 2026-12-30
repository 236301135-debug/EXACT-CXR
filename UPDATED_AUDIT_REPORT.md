# EXACT-CXR — UPDATED AUDIT REPORT (Detailed)

**Date:** 2026-12-21 · **Scope:** full project after Phase-1 audit + Experiments 06–09 + final test + organization.
**Status of originals:** baseline files (`src/model.py`, `src/train.py`, `src/train_experiment05.py`, `src/model_experiment05.py`) were never edited. All corrections live in isolated copies.

---

## 1. What was audited (Phase 1)

Files inspected in full: `model.py`, `model_experiment05.py`, `train.py`, `train_experiment05.py`, `dataset.py`, `dataloaders.py`, `augmentation.py`, `training_config.py`, `evaluate.py`, `evaluate_patient_level.py`, `predict.py`, `split_data.py`, `utils.py`, `preprocessing.py`.

### Confirmed findings (with evidence)

| # | Finding | Evidence |
|---|---|---|
| B1 | Stale `best_val_loss` in last checkpoint | Code order: last saved before best updated |
| B2 | Best-checkpoint logic inconsistent across stages; limited runs never save best | `train_experiment05.py` lines 487–538 |
| B3 | Warmup early-stopping could abort before fine-tuning | `stop_training` break propagated to outer loop |
| B4 | Smoke tests overwrote real experiment history/checkpoints | Fixed output paths, history rewritten per epoch |
| B5 | Logged LRs were post-scheduler (next epoch's LR) | `scheduler.step()` before row construction |
| B6 | Scheduler/early-stop driven by val loss with only 17 Pneumonia positives | Validation audit (17 images / 16 patients) |
| B7 | EXACT-Net omitted post-`norm5` ReLU | Forward ends at `f.norm5(x)`; module list ends at norm5 |
| B8 | No EXACT-Net evaluator; `evaluate.py`/`predict.py` were placeholders; `evaluate_patient_level.py` hardcoded Exp03 baseline | File inspection |
| S1 | Sampler mostly oversamples label-negative images | Recomputed: 91.4% of images from Pneumonia-positive patients have label 0 (Cardiomegaly 76.5%) |
| S2 | `POS_WEIGHT=[5.92,3.93]` = √(patient-level neg/pos) in train, undocumented, stacked on sampler | Reverse-engineered exactly: √(2700/77)=5.92, √(2608/169)=3.93 |
| S3 | Corrupt image crash risk | Later proven: exactly 1/12,120 files unreadable (`00000963_011.png`, non-PNG header) |
| S4 | Validation/test underpowered | Val Pneumonia 17; Test 23 images / 17 patients |

### Verified correct (no change needed)
- Patient-level split construction (disjoint, stratified): 2,777/595/596 patients.
- `CXRDataset` fail-fast checks (split validity, columns, file existence, binary labels).
- Frozen-backbone BN handling (`features.eval()` in warmup).
- Optimizer parameter groups (backbone vs classifier LRs).
- Parameter arithmetic: 6,953,856 + 873,509 = 7,827,365 (re-summed).
- `--max-val-batches 0` = unlimited (falsy check) — confirmed in code.
- `validate()` concatenates full-set predictions before AUROC/AUPRC — correct.

---

## 2. Corrections implemented (isolated, verified one batch at a time)

| Batch | File(s) | Change | Verification |
|---|---|---|---|
| 1 | `train_experiment06.py` (new) | Experiment-isolated output dirs; smoke runs → `*_smoke` files only; checkpoints store `run_metadata` + `scheduler_state_dict` | Smoke run; Exp05 hashes unchanged; checkpoint keys inspected |
| 2 | `train_experiment06.py` | LR logged = LR used that epoch; best-checkpoint update before last-save (fixes B1); early stopping counts only in fine-tune (fixes B3 partial) | Smoke history row; `best_val_loss` in epoch-3 checkpoint equals history exactly (empirical) |
| Resume | `train_experiment06/07/08/09.py` | `--resume <ckpt>`: restores model/optimizer/scheduler/history/counter; rejects smoke checkpoints and mismatched stage epochs | Used successfully after 3 server-restart cancellations (Exp06 ep5→6, Exp07 ep5→7, Exp08 ep4→6, Exp09 ep2→7) |
| Data | `dataset.py` (backup kept) + v2 manifest | Excluded 1 corrupt image; original manifest preserved | Full 12,120-image scan (16 s); v2: 12,119 rows, patient counts/disjointness unchanged |
| Eval | `evaluate_exactnet.py` (new) | Image + patient (mean/max) metrics, prevalence baselines, patient-cluster bootstrap CIs, label-order assert, test guard (`--allow-test`), `--arch` for all 3 architectures | Reproduced trainer history exactly (Exp06 warmup); test guard exit 1 verified |
| Exp08 | `model_experiment08.py` | ReLU after `norm5` (ablation for B7) | Forward/freeze tests pass; params unchanged |
| Exp09 | `dataset_uncertainty.py`, `dataloaders_uncertainty.py`, `train_experiment09.py` | Ambiguous negatives (0 & NoFinding=0) weighted 0.25; validation selection unchanged | Smoke-tested; full run completed |

**Never edited:** `src/model.py`, `src/train.py`, `src/train_experiment05.py`, `src/model_experiment05.py`, `src/augmentation.py`, `src/dataloaders.py` (original sampler), `src/training_config.py`.

---

## 3. Experiments run (identical protocol unless noted)

Protocol: DenseNet121 pretrained, 224×224, batch 8, CPU; BCE pos_weight [5.92, 3.93]; patient sampler 1/3/4/4; AdamW 1e-4/1e-5; 3 warmup + ≤5 fine-tune epochs; full validation/epoch; seed 42.

| Exp | Model | Best checkpoint | Image AUROC Pneu / Cardio (val) | Notes |
|---|---|---|---|---|
| 06 | EXACT-Net v1 | ep3 warmup (val 0.2755) | 0.637 / 0.798 | Fine-tune never improved val loss |
| 07 | DenseNet121 baseline | ep4 ft-ep1 (val 0.2520) | 0.659 / 0.825 | **Best single model on validation** |
| 08 | EXACT-Net + ReLU | ep3 warmup (val 0.2707) | 0.630 / 0.816 | Within noise vs Exp06 |
| 09 | EXACT-Net, unc. loss | ep4 ft-ep1 (val 0.2996); last ep7 | best 0.634/0.791; **last 0.708/0.779** | Best Pneumonia ranking single ckpt (last) |

Frozen-backbone control (Exp06 archive warmup ep3): image 0.590/0.800; patient-max 0.853/0.872.

### Ensembles (validation, mean of saved probabilities)
- All-8-checkpoint (E): image 0.647 / **0.851**; patient-max 0.858 / **0.904**.
- Flip-TTA: rejected (+0.017 Pneumonia, −0.020 Cardiomegaly).

---

## 4. Final test results (Ensemble E, pre-selected on validation, evaluated ONCE)

Test: 2,056 images / 596 patients. Pneumonia: 23 pos images / 17 pos patients. Cardiomegaly: 58 / 36.

| Level | Pneumonia AUROC [95% CI] | Pneumonia AUPRC [CI] | Cardiomegaly AUROC [CI] | Cardiomegaly AUPRC [CI] |
|---|---|---|---|---|
| Image | 0.719 [0.615, 0.805] | 0.038 [0.014, 0.085] | 0.833 [0.773, 0.881] | 0.173 [0.102, 0.301] |
| Patient mean | 0.816 [0.711, 0.897] | 0.124 [0.062, 0.274] | 0.873 [0.816, 0.919] | 0.293 [0.185, 0.449] |
| Patient max | 0.840 [0.735, 0.926] | 0.189 [0.080, 0.418] | 0.883 [0.827, 0.932] | 0.345 [0.235, 0.530] |

Prevalence AUPRC baselines: image 0.011/0.028; patient 0.029/0.060. All estimates exceed baselines; patient CIs exclude chance.

---

## 5. What improved (before → after)

| Area | Before | After |
|---|---|---|
| Experiment records | Smoke overwrote real runs | Smoke-isolated `*_smoke` files; Exp05 hashes provably unchanged |
| Checkpoint integrity | No config/scheduler state; stale best loss | `run_metadata` + scheduler + counter stored; ordering fixed; strict-load verified |
| Interruptions | Restart = lost run | `--resume` restores full state; 4 restarts absorbed with zero epoch loss |
| Data integrity | Silent crash risk (1 corrupt file) | Full scan; v2 manifest; audit CSV; original preserved |
| Evaluation | Baseline-only, import-time, hardcoded paths | Argument-driven evaluator: image+patient, CIs, prevalence baselines, test guard, 3 architectures |
| Model selection evidence | 1-batch smoke (NaN metrics) | 4 full experiments + frozen control + ensembles, all with CIs |
| Documentation | README only (placeholder src claimed) | `EXPERIMENTS.md`, `FINAL_REPORT.md`, this audit, organized index |
| Organization | Scattered step files | `outputs/organized/` 7 categories (performance/graphs/testing/training/results/architecture/other), copy-only |

## 6. What did NOT improve (honest negatives)

- **EXACT-Net complexity did not beat the baseline** on validation (Exp07 led most metrics). Attention/multi-scale/split heads: unproven.
- **Fine-tuning never helped** val loss in any experiment — frozen or epoch-1 models won. Backbone LR 1e-5 with ≤299 positives/epoch likely overfits; lower LR / fewer trainable blocks untested.
- **ReLU ablation (B7):** inconclusive (within noise).
- **Image-level Pneumonia** remains bottlenecked by weak labels + 17–23 positives; CIs wide. 0.9+ image AUROC is not credibly achievable on this data without leakage.
- **Calibration:** unassessed; probabilities inflated by sampler×pos_weight. No clinical thresholds claimed.
- Single seed only; no external validation; CPU-only.

## 7. Remaining risks / open items

1. Checkpoint selection by weighted val loss misses ranking peaks (Exp09 ep6: image Pneumonia 0.718, unretained). Future: select by validation AUPRC composite.
2. Test set now used once — any further test peeking invalidates it. Future work must use validation or a new holdout.
3. `evaluate.py`/`predict.py`/`utils.py`/`preprocessing.py` still placeholders in `src/` (real logic lives in `evaluate_exactnet.py`, `augmentation.py`).
4. `training_config.py` prints on import; CWD-relative paths throughout.
5. Ensemble E is 8 checkpoints (~300 MB) — deployment would need distillation/pruning study.

## 7a. Experiment 10 — positive-only training (added 2026-12-22)

User-requested ablation: train EXACT-Net v1 on the 393 explicitly-positive
train images only (sheet `Pneumonia_Cardiomegaly_filtered_manifest.csv` has
1,423 rows, but only 173 files exist locally; labels match v2 exactly where
overlapping). Full-validation result: image AUROC 0.617/0.568 (best) —
Cardiomegaly collapsed vs 0.851 ensemble; val loss 1.457 confirms over-firing
on negatives. **Positive-only training is harmful without negative
supervision.** Positive-only dataset folder `data/positive_only_550/`
(550 imgs) retained as artifact; see EXPERIMENTS.md.

## 7c. Experiment 11 + Ensemble G (added 2026-12-22)

Positives (393) + 250 reliable negatives, Asymmetric Loss, mean-AUROC
checkpoint selection (after fixing a selection bug in the first Exp11 run;
buggy run archived, trainer corrected and recompiled). Corrected best
(epoch 3): image 0.693/0.724, patient-max 0.899/0.815 (validation).
Ensemble G (10 checkpoints incl. Exp11 best+last): image 0.663/0.848,
patient-max **0.901/0.904** — best validation composite (mean image AUROC
0.756 vs E 0.749). Test remains untouched for G (E is the only
test-evaluated predictor) pending a formal re-selection decision.

## 7d. Ensemble G test (posthoc, added 2026-12-22)

At user direction, G was evaluated on test once (posthoc re-selection):
image 0.690/0.823, patient-max 0.833/0.876 — **below pre-selected E**
(0.719/0.833; 0.840/0.883). E remains the final predictor. Lesson recorded:
validation-best ≠ test-best with 17–23 positives (winner's curse).

## 7e. Experiment 12 + Ensemble I (added 2026-12-22)

Positives + ALL reliable negatives (4,757 imgs), ASL (eps 1e-6 after
float32 saturation crash at ep6; resumed cleanly), AUROC selection.
Best (ep2): image 0.695/0.775. Ensemble I (12 ckpts): image mean AUROC
0.758, patient-max **0.906/0.901** (validation) — best validation
composite. Not test-evaluated (E official; G posthoc lesson applied).

## 7f. Ensemble I test + thresholds (posthoc, added 2026-12-22)

I test: image 0.705/0.829, patient-max 0.833/0.881 — not better than
pre-selected E (second winner's-curse confirmation). I validation
thresholds/calibration: patient-max F1-thr Sens .750/.500, Spec
.914/.957; ECE 0.10–0.14 (worse than E's 0.02–0.04). E remains final.

## 7g. Experiment 13 seed ensembles (added 2026-12-23)

Warmup-only seed members {42,7,123}×{EXACT-Net,baseline}: single-seed
image AUROC varies widely (Pneumonia 0.55–0.65). J (6 seeds): patient-max
0.861/0.876. K (I+seeds, 16 ckpts): patient-max 0.904/0.894, image mean
0.754 ≈ I (0.758). **I remains validation leader; E remains official
test predictor.** Test not evaluated for J/K.

## 7h. Exp14 seed7 + Exp15 fresh-split (added 2026-12-28)

Disk-full incident during parallel training corrupted Exp14-seed123
`last` checkpoint (verified unreadable); valid epoch-1 `best` used for
resume. Exp14-seed7 best (ep7): image 0.704/0.784, patient-max
0.901/0.892 (old split). Exp15 fresh split best (ep5): image
0.724/0.818, patient-max 0.883/0.877 — strong within its own protocol;
Exp15 test locked. Evaluator for Exp15 is isolated
(`src/evaluate_exp15.py`); old evaluator cannot score the fresh split.

## 7i. Final ensembles L/M (added 2026-12-28)

Exp14 seed123 completed via valid-checkpoint resume (best ep5: image
0.702/0.793). L (I+seed7): patient-max 0.909/0.909. **M (I+all Exp14,
16 ckpts): image mean AUROC 0.765, patient-max 0.911/0.909,
patient-mean Cardiomegaly 0.913 — best validation composite.**
Not test-evaluated (E official). Disk recovered to ~2 GB free.

## 7n. Streamlit Cloud pickle/NumPy fix (2026-12-30)

Cloud failed loading the Step-11 Pneumonia artifact because pickle referred
to `numpy._core.numeric` while Cloud had NumPy 1.x. Converted scaler +
logistic regression weights into portable JSON
`outputs/step11_pneumonia_xrv_feature_lr.json`; app now loads JSON first,
legacy pickle fallback retained. JSON implementation recreates StandardScaler
and binary logistic inference. Verified against pickle on 8×1024 feature
vectors: max probability difference 1.8e-35. App compiles and Streamlit
smoke serves HTTP 200 without errors. JSON artifact ~63 KB and tracked.

## 7m. Streamlit Cloud dependency fix (2026-12-30)

Cloud deploy log showed `opencv-python-headless==5.0.0` unavailable. Fixed
requirements to available `opencv-python-headless==4.11.0.86`, pinned
`numpy==1.26.4` (Cloud Python 3.12 wheel verified), and runtime 3.12.
Local Python 3.13 dry-run cannot build NumPy 1.26.4 (no 3.13 wheel), but
Streamlit's Python 3.12 wheel resolution was explicitly verified via
`pip download --python-version 312 --platform manylinux2014_x86_64`.

## 7j. FINALISATION (2026-12-28)

Project frozen. Official predictor = Ensemble E via
`src/final_predictor.py` (verified: 8 members, strict loads, output
(2,2) finite in [0,1]). `FINAL_MODEL.md` documents the frozen contract,
member list, and untouched-test results. Organized index corrected
(07_other = 3 files; checkpoint/code duplicates removed during the
disk incident — originals intact). INDEX, BEST_RESULTS_MATRIX,
EXPERIMENTS, FINAL_REPORT all synchronized root + organized copies.
No further test evaluations; any future work needs a new locked split
(Exp15 fresh split exists; its test remains unevaluated) or the missing
NIH images via `scripts/build_expanded_dataset.py`.

## 7k. Exp15 TEST evaluation (added 2026-12-28)

Fresh-split test (1,870 imgs), validation-selected epoch-5 checkpoint,
evaluated once with --allow-test: image 0.640/0.802, patient-max
0.856/0.886. Exp15-family result only; old-split official test
(Ensemble E) unchanged. No further Exp15 test looks.

## 7l. Exp16 architecture verdict (added 2026-12-28)

Fair test (baseline+cleanASL vs EXACT-Net+cleanASL, paired bootstrap):
ties on image AUROC/AUPRC + patient-max Pneumonia; baseline significantly
wins patient-max Cardiomegaly. EXACT-Net attention/fusion: no demonstrated
advantage. Full panel: outputs/metrics/exactnet_win_analysis/.

## 7b. Threshold / calibration / error analysis (added 2026-12-22)

Ensemble E thresholds derived on validation only (F1-opt, Youden,
Sens@Spec>=0.90/0.95, thr=0.5), Brier + 10-bin ECE, and FN/FP error analysis
by NoFinding/patient-image-count. Key result: validation image Pneumonia
F1-threshold sensitivity is only 0.118 (17 positives) — F1-optimal thresholds
are unstable and not deployable; Sens@Spec operating points and patient-level
aggregation are the defensible reporting choices. Test application was
reporting-only. Details: `outputs/metrics/validation_threshold_analysis/`
(+ copies in organized `01_performance/`, `02_graphs/`, `05_results/`).

## 8. Reproducibility checklist

- Seeds: 42 everywhere (sampler generator seeded at import in `dataloaders.py`).
- Commands: `python -m src.train_experiment06` (07: `train_baseline_exp07`, 08: `train_experiment08`, 09: `train_experiment09`); resume via `--resume <last_ckpt>`.
- Eval: `python -m src.evaluate_exactnet --arch <arch> --checkpoint <ckpt> [--split test --allow-test]`.
- Manifests: `step12_patient_split_manifest_v2.csv` is the active one (12,119 rows).
- All metrics/predictions/graphs: see `outputs/organized/INDEX.md`.
