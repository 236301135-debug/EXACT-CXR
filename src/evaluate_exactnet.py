"""
EXACT-CXR — EXACT-Net evaluation (image-level + patient-level).

Isolated evaluator for Experiment 06 checkpoints. The test split is
guarded: it can only be evaluated with an explicit --allow-test flag,
so the test set cannot be used accidentally for model selection.

Metrics: AUROC, AUPRC (with prevalence baseline), positive/negative
counts, and patient-cluster bootstrap 95% CIs. Patient-level
aggregation is reported for both mean-probability and max-probability.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import CXRDataset
from src.model import create_model as create_baseline
from src.model_experiment05 import create_model as create_exactnet_v1
from src.model_experiment08 import create_model as create_exactnet_relu
from src.training_config import BATCH_SIZE, DEVICE, RANDOM_SEED

MODEL_FACTORIES = {
    "exactnet_v1": create_exactnet_v1,
    "exactnet_relu": create_exactnet_relu,
    "densenet121_baseline": create_baseline,
}

CLASS_NAMES = ["Pneumonia", "Cardiomegaly"]
TARGET_COLS = ["target_Pneumonia", "target_Cardiomegaly"]


def safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def safe_ap(y_true, y_prob):
    if int(np.sum(y_true)) == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def bootstrap_ci_patient_rows(y_true, y_prob, n_boot, rng):
    """Percentile CI resampling patients (rows of patient-level frame)."""
    n = len(y_true)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y_true[idx], y_prob[idx]
        if len(np.unique(yb)) > 1:
            aucs.append(roc_auc_score(yb, pb))
        if int(np.sum(yb)) > 0:
            aps.append(average_precision_score(yb, pb))

    def summ(vals):
        if len(vals) < 10:
            return [float("nan"), float("nan")]
        return [float(x) for x in np.percentile(vals, [2.5, 97.5])]

    return summ(aucs), summ(aps)


def bootstrap_ci_image_cluster(df, labels, probs, col, n_boot, rng):
    """CI for image-level metrics resampling patients (clusters), so
    multiple images per patient are not treated as independent."""
    patients = df["Patient ID"].unique()
    # row positions 0..n-1 (df already reset_index)
    groups = []
    pid_array = df["Patient ID"].to_numpy()
    for pid in patients:
        groups.append(np.where(pid_array == pid)[0])

    aucs, aps = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(patients), size=len(patients))
        idx = np.concatenate([groups[i] for i in pick])
        yb, pb = labels[idx, col], probs[idx, col]
        if len(np.unique(yb)) > 1:
            aucs.append(roc_auc_score(yb, pb))
        if int(np.sum(yb)) > 0:
            aps.append(average_precision_score(yb, pb))

    def summ(vals):
        if len(vals) < 10:
            return [float("nan"), float("nan")]
        return [float(x) for x in np.percentile(vals, [2.5, 97.5])]

    return summ(aucs), summ(aps)


def main(args):
    if args.split == "test" and not args.allow_test:
        parser_error = "Test split requires explicit --allow-test flag."
        raise SystemExit(parser_error)

    rng = np.random.default_rng(RANDOM_SEED)

    dataset = CXRDataset(split=args.split)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    # weights_only=False: checkpoint is produced by our own trainer
    # in this project; loaded on CPU only.
    checkpoint = torch.load(
        args.checkpoint, map_location=DEVICE, weights_only=False
    )
    model = MODEL_FACTORIES[args.arch](pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            if args.limit_batches and i >= args.limit_batches:
                break
            probs = torch.sigmoid(model(images.to(DEVICE)))
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels).astype(int)

    df = dataset.df.reset_index(drop=True).iloc[: len(probs)].copy()
    manifest_labels = df[TARGET_COLS].to_numpy(dtype=int)
    if not np.array_equal(labels, manifest_labels):
        raise RuntimeError("Label order mismatch vs manifest. Aborting.")

    for j, name in enumerate(CLASS_NAMES):
        df[f"{name}_probability"] = probs[:, j]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_partial" if args.limit_batches else ""
    prefix = f"{args.arch}_{args.split}{suffix}"

    df_out = df[["Image Index", "Patient ID", "split"] + TARGET_COLS
               + [f"{n}_probability" for n in CLASS_NAMES]].copy()
    df_out.to_csv(out_dir / f"{prefix}_image_predictions.csv", index=False)

    results = {
        "checkpoint": str(args.checkpoint),
        "arch": args.arch,
        "split": args.split,
        "limit_batches": args.limit_batches,
        "n_images": int(len(df)),
        "n_patients": int(df["Patient ID"].nunique()),
        "bootstrap": args.bootstrap,
        "image_level": {},
        "patient_level_mean": {},
        "patient_level_max": {},
    }

    for j, name in enumerate(CLASS_NAMES):
        y, p = labels[:, j], probs[:, j]
        prev = float(np.mean(y)) if len(y) else float("nan")
        auc_ci, ap_ci = bootstrap_ci_image_cluster(
            df, labels, probs, j, args.bootstrap, rng
        )
        results["image_level"][name] = {
            "AUROC": safe_auc(y, p),
            "AUROC_95CI": auc_ci,
            "AUPRC": safe_ap(y, p),
            "AUPRC_95CI": ap_ci,
            "prevalence_baseline_AUPRC": prev,
            "positive_images": int(np.sum(y)),
            "negative_images": int(len(y) - np.sum(y)),
        }

    patient_df = df.groupby("Patient ID", as_index=False).agg(
        Pneumonia_label=("target_Pneumonia", "max"),
        Cardiomegaly_label=("target_Cardiomegaly", "max"),
        Pneumonia_mean=("Pneumonia_probability", "mean"),
        Cardiomegaly_mean=("Cardiomegaly_probability", "mean"),
        Pneumonia_max=("Pneumonia_probability", "max"),
        Cardiomegaly_max=("Cardiomegaly_probability", "max"),
        Image_count=("Image Index", "count"),
    )
    patient_df.to_csv(
        out_dir / f"{prefix}_patient_predictions.csv", index=False
    )

    for agg, store in [("mean", "patient_level_mean"),
                       ("max", "patient_level_max")]:
        for name in CLASS_NAMES:
            y = patient_df[f"{name}_label"].to_numpy(dtype=int)
            p = patient_df[f"{name}_{agg}"].to_numpy(dtype=float)
            prev = float(np.mean(y)) if len(y) else float("nan")
            auc_ci, ap_ci = bootstrap_ci_patient_rows(
                y, p, args.bootstrap, rng
            )
            results[store][name] = {
                "AUROC": safe_auc(y, p),
                "AUROC_95CI": auc_ci,
                "AUPRC": safe_ap(y, p),
                "AUPRC_95CI": ap_ci,
                "prevalence_baseline_AUPRC": prev,
                "positive_patients": int(np.sum(y)),
                "negative_patients": int(len(y) - np.sum(y)),
            }

    metrics_path = out_dir / f"{prefix}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Split: {args.split} | images: {len(df)} | "
          f"patients: {df['Patient ID'].nunique()}")
    for level in ["image_level", "patient_level_mean", "patient_level_max"]:
        print(f"\n{level.upper()}")
        for name in CLASS_NAMES:
            r = results[level][name]
            print(f"  {name}: AUROC={r['AUROC']:.4f} {r['AUROC_95CI']} | "
                  f"AUPRC={r['AUPRC']:.4f} {r['AUPRC_95CI']} | "
                  f"baseline AUPRC={r['prevalence_baseline_AUPRC']:.4f}")
    print(f"\nSaved: {metrics_path}")
    print("EVALUATION COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EXACT-Net image/patient-level evaluation"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="validation",
                        choices=["validation", "test"])
    parser.add_argument("--arch", default="exactnet_v1",
                        choices=list(MODEL_FACTORIES.keys()),
                        help="Architecture matching the checkpoint.")
    parser.add_argument("--allow-test", action="store_true",
                        help="Required to evaluate the test split.")
    parser.add_argument("--output-dir",
                        default="outputs/metrics/experiment_06")
    parser.add_argument("--limit-batches", type=int, default=0,
                        help="0 = full split (default).")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parsed = parser.parse_args()
    if parsed.limit_batches < 0 or parsed.bootstrap < 0:
        parser.error("Batch/bootstrap counts cannot be negative.")
    main(parsed)
