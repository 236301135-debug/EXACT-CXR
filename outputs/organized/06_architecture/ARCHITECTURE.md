# EXACT-CXR — Architecture Summary

## Baseline DenseNet121 (`model.py`)
- Pretrained DenseNet121 backbone (ImageNet weights).
- Classifier: Dropout(0.30) → Linear(1024 → 2 logits).
- Output order: [Pneumonia, Cardiomegaly].
- Parameters: ~6.96M.

## EXACT-Net v1 (`model_experiment05.py`)
- DenseNet121 feature extractor; taps f2 (512 ch), f3 (1024 ch), f4 (1024 ch).
- ChannelAttention + SpatialAttention applied to f4.
  - Note: v1 does NOT apply ReLU after `norm5` (see Exp 08 ablation).
- MultiScaleFusion: GAP per scale → Linear→LayerNorm→GELU projection to 256-d
  → learnable softmax scale attention → weighted fusion → LayerNorm.
- Two independent heads: Linear(256→128) → LayerNorm → GELU → Dropout(0.35)
  → Linear(128→1) each.
- Parameters: backbone 6,953,856 + classifier 873,509 = 7,827,365.

## EXACT-Net + ReLU (`model_experiment08.py`)
- Identical to v1 except ReLU applied after `norm5` before fusion input.
- Ablation result: within bootstrap noise vs v1 (not proven better/worse).

## Final predictor (selected on validation, tested once)
- Ensemble E: equal probability average of 8 checkpoints
  (Exp06 best/last, Exp07 best/last, Exp08 best/last, Exp09 best/last).
- Test image AUROC: Pneumonia 0.719, Cardiomegaly 0.833.
- Test patient-max AUROC: Pneumonia 0.840, Cardiomegaly 0.883.

## Training protocol (Exp 06–09, identical)
Image 224×224, batch 8, CPU; BCEWithLogitsLoss pos_weight [5.92, 3.93];
disease-aware patient sampler (1/3/4/4); AdamW classifier LR 1e-4,
backbone LR 1e-5, weight decay 1e-4; 3-epoch frozen warmup → up to
5-epoch fine-tune; full validation each epoch; seed 42.
Exp 09 only change: ambiguous negatives (label 0, NoFinding=0) weighted 0.25.
