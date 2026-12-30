# EXACT-CXR — BEST RESULTS MATRIX (TOP SUMMARY)

# 🏆 MODEL NAME: EXACT-Net
## Official final: Ensemble E of EXACT-Net — TOP test results: Image AUROC Pneumonia 0.719 / Cardiomegaly 0.833 · Patient-max 0.840 / 0.883

Generated from saved JSON metrics. **Official final predictor = Ensemble E** (selected on validation before test). Ensemble G and per-cell maxima are diagnostic/posthoc and must not be read as test-selected winners.

## 1) OFFICIAL FINAL TEST — Ensemble E (pre-selected)

### Ensemble E — untouched test (2,056 images / 596 patients)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.719 [0.615, 0.805] | 0.038 | 0.832 [0.773, 0.881] | 0.173 |
| Patient mean | 0.816 [0.711, 0.897] | 0.124 | 0.873 [0.816, 0.919] | 0.293 |
| Patient max | 0.840 [0.735, 0.926] | 0.189 | 0.882 [0.827, 0.932] | 0.345 |

## 2) ENSEMBLE G (posthoc candidate)

### Ensemble G — validation (10 checkpoints)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.663 [0.509, 0.794] | 0.024 | 0.848 [0.803, 0.893] | 0.144 |
| Patient mean | 0.843 [0.772, 0.905] | 0.114 | 0.899 [0.851, 0.933] | 0.336 |
| Patient max | 0.901 [0.836, 0.950] | 0.237 | 0.904 [0.867, 0.938] | 0.416 |

### Ensemble G — test (posthoc, for comparison only)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.690 [0.553, 0.795] | 0.040 | 0.823 [0.762, 0.876] | 0.169 |
| Patient mean | 0.784 [0.668, 0.880] | 0.105 | 0.863 [0.807, 0.909] | 0.272 |
| Patient max | 0.833 [0.723, 0.922] | 0.189 | 0.876 [0.820, 0.926] | 0.328 |

## 2b) ENSEMBLE I (posthoc, 12 checkpoints)

### Ensemble I — validation (12 checkpoints)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.669 [0.532, 0.791] | 0.026 | 0.846 [0.802, 0.893] | 0.145 |
| Patient mean | 0.860 [0.797, 0.916] | 0.124 | 0.899 [0.849, 0.934] | 0.339 |
| Patient max | 0.906 [0.847, 0.954] | 0.243 | 0.901 [0.860, 0.937] | 0.423 |

### Ensemble I — test (posthoc, for comparison only)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.705 [0.577, 0.809] | 0.042 | 0.829 [0.770, 0.879] | 0.162 |
| Patient mean | 0.798 [0.673, 0.898] | 0.119 | 0.870 [0.818, 0.913] | 0.275 |
| Patient max | 0.833 [0.713, 0.929] | 0.202 | 0.881 [0.830, 0.929] | 0.328 |

## 2c) FINAL ENSEMBLES L/M (I + Exp14 seeds, validation-selected)

### Ensemble L — validation (I12 + Exp14 seed7 best/last, 14 ckpts)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.680 [0.538, 0.808] | 0.028 | 0.847 [0.801, 0.891] | 0.144 |
| Patient mean | 0.863 [0.799, 0.922] | 0.134 | 0.910 [0.867, 0.942] | 0.352 |
| Patient max | 0.909 [0.846, 0.957] | 0.266 | 0.909 [0.872, 0.944] | 0.426 |

### Ensemble M — validation (I12 + Exp14 all, 16 ckpts) — BEST VALIDATION COMPOSITE

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.686 [0.559, 0.802] | 0.028 | 0.845 [0.796, 0.889] | 0.142 |
| Patient mean | 0.863 [0.797, 0.921] | 0.134 | 0.912 [0.870, 0.946] | 0.367 |
| Patient max | 0.911 [0.853, 0.957] | 0.275 | 0.909 [0.869, 0.944] | 0.433 |

## 2d) EXPERIMENT 15 — FRESH SPLIT (own protocol, test locked)

### Exp15 best (epoch 5) — fresh-split validation (1,887 images)

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.724 [0.626, 0.825] | 0.021 | 0.818 [0.748, 0.859] | 0.234 |
| Patient mean | 0.805 [0.736, 0.870] | 0.076 | 0.873 [0.822, 0.916] | 0.280 |
| Patient max | 0.883 [0.837, 0.928] | 0.126 | 0.877 [0.825, 0.922] | 0.385 |

### Exp15 last (epoch 8) — fresh-split validation

| Level | Pneumonia AUROC | Pneumonia AUPRC | Cardiomegaly AUROC | Cardiomegaly AUPRC |
|---|---:|---:|---:|---:|
| Image | 0.689 [0.559, 0.815] | 0.029 | 0.810 [0.731, 0.855] | 0.230 |
| Patient mean | 0.779 [0.673, 0.863] | 0.070 | 0.887 [0.837, 0.929] | 0.350 |
| Patient max | 0.856 [0.771, 0.925] | 0.145 | 0.887 [0.837, 0.934] | 0.367 |

## 3) VALIDATION LEADERBOARD

### Validation ranking by mean image AUROC

Sorted by mean of Pneumonia+Cardiomegaly image AUROC. Use with patient-level columns and CIs in source JSONs.

| Rank | Model | Mean image AUROC | Image Pneu AUROC | Image Cardio AUROC | Patient-max Pneu | Patient-max Cardio |
|---:|---|---:|---:|---:|---:|---:|
| 1 | M_I12_plus_exp14all | 0.765 | 0.686 | 0.845 | 0.911 | 0.909 |
| 2 | L_I12_plus_exp14s7 | 0.763 | 0.680 | 0.847 | 0.909 | 0.909 |
| 3 | H_G_plus_exp12best | 0.759 | 0.671 | 0.846 | 0.902 | 0.903 |
| 4 | I_G_plus_exp12both | 0.758 | 0.669 | 0.846 | 0.906 | 0.901 |
| 5 | F_E_plus_exp11best | 0.757 | 0.666 | 0.849 | 0.888 | 0.904 |
| 6 | G_E_plus_exp11both | 0.756 | 0.663 | 0.848 | 0.901 | 0.904 |
| 7 | K_I12_plus_seed6 | 0.754 | 0.669 | 0.839 | 0.904 | 0.894 |
| 8 | D_best_per_experiment | 0.749 | 0.655 | 0.843 | 0.853 | 0.899 |
| 9 | E_all_eight | 0.749 | 0.646 | 0.851 | 0.858 | 0.904 |
| 10 | Exp14 ASL s123 best | 0.748 | 0.702 | 0.793 | 0.894 | 0.865 |
| 11 | A_best_of_each_arch | 0.747 | 0.658 | 0.837 | 0.862 | 0.900 |
| 12 | B_three_ckpt | 0.745 | 0.654 | 0.836 | 0.858 | 0.894 |
| 13 | Exp14 ASL s7 best | 0.744 | 0.704 | 0.784 | 0.901 | 0.892 |
| 14 | Exp09 Uncertainty last | 0.744 | 0.708 | 0.779 | 0.873 | 0.886 |
| 15 | C_all_four | 0.743 | 0.638 | 0.847 | 0.861 | 0.900 |
| 16 | Exp07 Baseline best | 0.742 | 0.659 | 0.825 | 0.863 | 0.900 |
| 17 | Exp12 CleanFullNeg best | 0.735 | 0.695 | 0.775 | 0.880 | 0.857 |
| 18 | Seed exactnet s123 | 0.733 | 0.653 | 0.812 | 0.874 | 0.873 |
| 19 | J_seed6_warmup | 0.731 | 0.647 | 0.814 | 0.861 | 0.876 |
| 20 | Exp14 ASL s123 last | 0.728 | 0.684 | 0.773 | 0.891 | 0.887 |
| 21 | Exp08 EXACT-Net+ReLU best | 0.723 | 0.630 | 0.816 | 0.880 | 0.867 |
| 22 | Exp14 ASL s7 last | 0.719 | 0.668 | 0.769 | 0.891 | 0.884 |
| 23 | Exp12 CleanFullNeg last | 0.718 | 0.646 | 0.790 | 0.897 | 0.878 |
| 24 | Exp06 EXACT-Net best | 0.717 | 0.637 | 0.798 | 0.864 | 0.870 |
| 25 | Exp09 Uncertainty best | 0.712 | 0.634 | 0.791 | 0.832 | 0.893 |
| 26 | Exp11 Clean+ASL best | 0.708 | 0.693 | 0.724 | 0.899 | 0.815 |
| 27 | Exp08 EXACT-Net+ReLU last | 0.696 | 0.626 | 0.765 | 0.896 | 0.843 |
| 28 | Exp06 EXACT-Net last | 0.695 | 0.621 | 0.768 | 0.883 | 0.859 |
| 29 | Seed exactnet s7 | 0.691 | 0.647 | 0.735 | 0.877 | 0.843 |
| 30 | Exp07 Baseline last | 0.672 | 0.563 | 0.781 | 0.836 | 0.860 |
| 31 | Exp11 Clean+ASL last | 0.661 | 0.617 | 0.705 | 0.903 | 0.832 |
| 32 | Seed baseline s123 | 0.660 | 0.595 | 0.725 | 0.837 | 0.811 |
| 33 | Seed baseline s7 | 0.651 | 0.583 | 0.719 | 0.840 | 0.818 |
| 34 | Exp10 Positive-only last | 0.622 | 0.626 | 0.618 | 0.810 | 0.736 |
| 35 | Exp10 Positive-only best | 0.592 | 0.617 | 0.568 | 0.836 | 0.709 |

**Best per cell (diagnostic, posthoc):**

| Metric | Best model | Value |
|---|---|---:|
| Image Pneumonia AUROC | Exp09 Uncertainty last | 0.708 |
| Image Cardiomegaly AUROC | E_all_eight | 0.851 |
| Image Pneumonia AUPRC | Seed exactnet s123 | 0.038 |
| Image Cardiomegaly AUPRC | Exp07 Baseline last | 0.156 |
| Patient-mean Pneumonia AUROC | L_I12_plus_exp14s7 | 0.863 |
| Patient-mean Cardiomegaly AUROC | M_I12_plus_exp14all | 0.912 |
| Patient-max Pneumonia AUROC | M_I12_plus_exp14all | 0.911 |
| Patient-max Cardiomegaly AUROC | M_I12_plus_exp14all | 0.909 |

## 4) TEST LEADERBOARD (diagnostic only)

### Test ranking by mean image AUROC

⚠️ Diagnostic only. E was pre-selected; do not re-select based on this table.

| Rank | Model | Mean image AUROC | Image Pneu AUROC | Image Cardio AUROC | Patient-max Pneu | Patient-max Cardio |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Ensemble E (official pre-selected) | 0.776 | 0.719 | 0.832 | 0.840 | 0.882 |
| 2 | Ensemble I (posthoc) | 0.767 | 0.705 | 0.829 | 0.833 | 0.881 |
| 3 | Exp07 Baseline last | 0.761 | 0.732 | 0.790 | 0.848 | 0.857 |
| 4 | Ensemble G (posthoc) | 0.757 | 0.690 | 0.823 | 0.833 | 0.876 |
| 5 | Exp07 Baseline best | 0.753 | 0.697 | 0.809 | 0.869 | 0.855 |
| 6 | Exp12 CleanFullNeg last | 0.748 | 0.726 | 0.771 | 0.821 | 0.830 |
| 7 | Exp08 EXACT-Net+ReLU last | 0.747 | 0.744 | 0.750 | 0.883 | 0.840 |
| 8 | Exp09 Uncertainty best | 0.740 | 0.755 | 0.725 | 0.846 | 0.855 |
| 9 | Exp06 EXACT-Net last | 0.739 | 0.712 | 0.766 | 0.867 | 0.832 |
| 10 | Exp08 EXACT-Net+ReLU best | 0.734 | 0.694 | 0.774 | 0.791 | 0.826 |
| 11 | Exp09 Uncertainty last | 0.723 | 0.694 | 0.752 | 0.840 | 0.847 |
| 12 | Exp06 EXACT-Net best | 0.723 | 0.698 | 0.748 | 0.801 | 0.832 |
| 13 | Exp12 CleanFullNeg best | 0.698 | 0.651 | 0.746 | 0.806 | 0.839 |
| 14 | Exp11 Clean+ASL best | 0.682 | 0.673 | 0.692 | 0.820 | 0.778 |
| 15 | Exp11 Clean+ASL last | 0.646 | 0.647 | 0.645 | 0.835 | 0.772 |

**Best per cell (diagnostic, posthoc):**

| Metric | Best model | Value |
|---|---|---:|
| Image Pneumonia AUROC | Exp09 Uncertainty best | 0.755 |
| Image Cardiomegaly AUROC | Ensemble E (official pre-selected) | 0.832 |
| Image Pneumonia AUPRC | Exp12 CleanFullNeg best | 0.066 |
| Image Cardiomegaly AUPRC | Ensemble E (official pre-selected) | 0.173 |
| Patient-mean Pneumonia AUROC | Exp08 EXACT-Net+ReLU last | 0.871 |
| Patient-mean Cardiomegaly AUROC | Ensemble E (official pre-selected) | 0.873 |
| Patient-max Pneumonia AUROC | Exp08 EXACT-Net+ReLU last | 0.883 |
| Patient-max Cardiomegaly AUROC | Ensemble E (official pre-selected) | 0.882 |

## Notes

- AUPRC baselines (prevalence): validation image Pneumonia 0.0087 / Cardiomegaly 0.0306; test image 0.0112 / 0.0282; patient test 0.0285 / 0.0604.
- Patient-max = max image probability per patient; patient label = any-image positive (matches weak annotation definition).
- Full CIs and counts are in each source JSON listed in the project registry (`EXPERIMENTS.md`).
