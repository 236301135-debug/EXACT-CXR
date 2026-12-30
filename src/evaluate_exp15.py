"""
EXACT-CXR - Experiment 15 evaluation (FRESH split only).

Uses dataset_exp15 (step17 split, split_exp15 column). Test split is
guarded behind --allow-test. Metrics mirror evaluate_exactnet.py:
image + patient(mean/max), prevalence baselines, bootstrap CIs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset_exp15 import CXRDatasetExp15
from src.evaluate_exactnet import (
    bootstrap_ci_image_cluster,
    bootstrap_ci_patient_rows,
    safe_ap,
    safe_auc,
)
from src.model_experiment05 import create_model
from src.training_config import BATCH_SIZE, DEVICE, RANDOM_SEED

CLASS_NAMES = ["Pneumonia", "Cardiomegaly"]
TARGET_COLS = ["target_Pneumonia", "target_Cardiomegaly"]


def main(args):
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Exp15 test split requires explicit --allow-test flag.")

    rng = np.random.default_rng(RANDOM_SEED)
    dataset = CXRDatasetExp15(split=args.split)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    checkpoint = torch.load(args.checkpoint, map_location=DEVICE, weights_only=False)
    model = create_model(pretrained=False)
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
        raise RuntimeError("Label order mismatch vs Exp15 manifest. Aborting.")

    for j, name in enumerate(CLASS_NAMES):
        df[f"{name}_probability"] = probs[:, j]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_partial" if args.limit_batches else ""
    prefix = f"exp15_{args.split}{suffix}"

    df_out = df[["Image Index", "Patient ID", "split_exp15"] + TARGET_COLS
               + [f"{n}_probability" for n in CLASS_NAMES]].copy()
    df_out.to_csv(out_dir / f"{prefix}_image_predictions.csv", index=False)

    results = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "split_system": "exp15_fresh_seed2024",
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
        auc_ci, ap_ci = bootstrap_ci_image_cluster(df, labels, probs, j, args.bootstrap, rng)
        results["image_level"][name] = {
            "AUROC": safe_auc(y, p), "AUROC_95CI": auc_ci,
            "AUPRC": safe_ap(y, p), "AUPRC_95CI": ap_ci,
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
    patient_df.to_csv(out_dir / f"{prefix}_patient_predictions.csv", index=False)

    for agg, store in [("mean", "patient_level_mean"), ("max", "patient_level_max")]:
        for name in CLASS_NAMES:
            y = patient_df[f"{name}_label"].to_numpy(dtype=int)
            p = patient_df[f"{name}_{agg}"].to_numpy(dtype=float)
            prev = float(np.mean(y)) if len(y) else float("nan")
            auc_ci, ap_ci = bootstrap_ci_patient_rows(y, p, args.bootstrap, rng)
            results[store][name] = {
                "AUROC": safe_auc(y, p), "AUROC_95CI": auc_ci,
                "AUPRC": safe_ap(y, p), "AUPRC_95CI": ap_ci,
                "prevalence_baseline_AUPRC": prev,
                "positive_patients": int(np.sum(y)),
                "negative_patients": int(len(y) - np.sum(y)),
            }

    metrics_path = out_dir / f"{prefix}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Exp15 split: {args.split} | images: {len(df)} | patients: {df['Patient ID'].nunique()}")
    for level in ["image_level", "patient_level_mean", "patient_level_max"]:
        print(f"\n{level.upper()}")
        for name in CLASS_NAMES:
            r = results[level][name]
            print(f"  {name}: AUROC={r['AUROC']:.4f} {r['AUROC_95CI']} | "
                  f"AUPRC={r['AUPRC']:.4f} {r['AUPRC_95CI']} | "
                  f"baseline AUPRC={r['prevalence_baseline_AUPRC']:.4f}")
    print(f"\nSaved: {metrics_path}")
    print("EXP15 EVALUATION COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp15 fresh-split evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--allow-test", action="store_true",
                        help="Required to evaluate the Exp15 test split.")
    parser.add_argument("--output-dir", default="outputs/metrics/experiment_15")
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parsed = parser.parse_args()
    if parsed.limit_batches < 0 or parsed.bootstrap < 0:
        parser.error("Batch/bootstrap counts cannot be negative.")
    main(parsed)
