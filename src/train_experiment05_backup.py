
import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import roc_auc_score, average_precision_score
from src.model_experiment05 import create_model, freeze_backbone, unfreeze_backbone
from src.dataloaders import train_loader, val_loader
from src.training_config import (
    DEVICE,
    POS_WEIGHT,
    BACKBONE_LR,
    CLASSIFIER_LR,
    WEIGHT_DECAY,
    WARMUP_EPOCHS,
    FINETUNE_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    RANDOM_SEED,
    CHECKPOINT_DIR,
    METRICS_DIR,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

CLASS_NAMES = ["Pneumonia", "Cardiomegaly"]

CHECKPOINT_DIR = Path("outputs/checkpoints/experiment_05")
METRICS_DIR = Path("outputs/metrics/experiment_05")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_exactnet_v1.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "last_exactnet_v1.pth"
HISTORY_PATH = METRICS_DIR / "training_history.csv"
GRAPH_PATH = METRICS_DIR / "training_curves.png"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 2. METRICS
# =========================================================

def safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float("nan")

    return float(roc_auc_score(y_true, y_prob))


def safe_auprc(y_true, y_prob):
    if np.sum(y_true) == 0:
        return float("nan")

    return float(average_precision_score(y_true, y_prob))


def calculate_metrics(labels, probabilities):
    results = {}

    for index, name in enumerate(CLASS_NAMES):
        y_true = labels[:, index].astype(int)
        y_prob = probabilities[:, index]

        results[f"{name}_AUROC"] = safe_auc(y_true, y_prob)
        results[f"{name}_AUPRC"] = safe_auprc(y_true, y_prob)
        results[f"{name}_Positive_Count"] = int(y_true.sum())

    return results


# =========================================================
# 3. TRAINING
# =========================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    max_batches=0,
    warmup=False,
):
    model.train()

    if warmup:
        model.features.eval()

    total_loss = 0.0
    total_samples = 0

    for batch_index, (images, labels) in enumerate(loader):

        if max_batches and batch_index >= max_batches:
            break

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("No training batches processed.")

    return total_loss / total_samples


# =========================================================
# 4. VALIDATION
# =========================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    max_batches=0,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    for batch_index, (images, labels) in enumerate(loader):

        if max_batches and batch_index >= max_batches:
            break

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss.")

        probabilities = torch.sigmoid(outputs)

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.append(labels.cpu().numpy())
        all_probabilities.append(probabilities.cpu().numpy())

    if total_samples == 0:
        raise RuntimeError("No validation batches processed.")

    labels_array = np.concatenate(all_labels, axis=0)
    probabilities_array = np.concatenate(all_probabilities, axis=0)

    average_loss = total_loss / total_samples

    metrics = calculate_metrics(
        labels_array,
        probabilities_array
    )

    return average_loss, metrics, total_samples


# =========================================================
# 5. CHECKPOINT
# =========================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    stage,
    best_val_loss,
):
    checkpoint = {
        "epoch": epoch,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "class_names": CLASS_NAMES,
        "image_size": 224,
        "random_seed": RANDOM_SEED,
        "positive_weights": POS_WEIGHT.tolist(),
    }

    torch.save(checkpoint, path)


# =========================================================
# 6. HISTORY CSV
# =========================================================

def save_history(history):

    if not history:
        return

    with open(HISTORY_PATH, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


# =========================================================
# 7. TRAINING GRAPHS
# =========================================================

def save_graphs(history):

    if not history:
        return

    epochs = [item["epoch"] for item in history]

    train_losses = [
        item["train_loss"] for item in history
    ]

    val_losses = [
        item["val_loss"] for item in history
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        epochs,
        train_losses,
        marker="o",
        label="Training loss"
    )

    axes[0].plot(
        epochs,
        val_losses,
        marker="o",
        label="Validation loss"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted BCE Loss")
    axes[0].legend()
    axes[0].grid(True)

    for name in CLASS_NAMES:

        values = [
            item[f"{name}_AUROC"]
            for item in history
        ]

        axes[1].plot(
            epochs,
            values,
            marker="o",
            label=f"{name} AUROC"
        )

    axes[1].set_title("Validation AUROC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUROC")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(GRAPH_PATH, dpi=200)
    plt.close(fig)


# =========================================================
# 8. MAIN TRAINING PIPELINE
# =========================================================

def main(args):

    set_seed(RANDOM_SEED)

    print("=" * 60)
    print("EXACT-CXR DENSENET121 TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Batch size:", train_loader.batch_size)
    print("Positive weights:", POS_WEIGHT.tolist())

    model = create_model(pretrained=True).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=POS_WEIGHT.to(DEVICE)
    )

    history = []

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    global_epoch = 0
    stop_training = False

    # -----------------------------------------------------
    # STAGE DEFINITIONS
    # -----------------------------------------------------

    stages = [
        ("warmup", args.warmup_epochs),
        ("finetune", args.finetune_epochs),
    ]

    start_time = time.time()

    # -----------------------------------------------------
    # STAGE 1 AND STAGE 2
    # -----------------------------------------------------

    for stage, stage_epochs in stages:

        if stage_epochs == 0:
            continue

        if stage == "warmup":

            print("\nSTAGE 1: FROZEN BACKBONE WARM-UP")

            freeze_backbone(model)

            optimizer = torch.optim.AdamW(
                model.classifier.parameters(),
                lr=CLASSIFIER_LR,
                weight_decay=WEIGHT_DECAY
            )

        else:

            print("\nSTAGE 2: FULL NETWORK FINE-TUNING")

            # Reset early stopping at the beginning of fine-tuning.
            epochs_without_improvement = 0

            unfreeze_backbone(model)

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": model.features.parameters(),
                        "lr": BACKBONE_LR,
                    },
                    {
                        "params": model.classifier.parameters(),
                        "lr": CLASSIFIER_LR,
                    },
                ],
                weight_decay=WEIGHT_DECAY
            )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=1
        )

        for stage_epoch in range(1, stage_epochs + 1):

            global_epoch += 1

            print("\n" + "-" * 60)
            print(
                f"Epoch {global_epoch} | "
                f"Stage: {stage} | "
                f"Stage epoch: {stage_epoch}/{stage_epochs}"
            )
            print("-" * 60)

            epoch_start = time.time()

            train_loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                max_batches=args.max_train_batches,
                warmup=(stage == "warmup"),
            )

            val_loss, metrics, val_count = validate(
                model,
                val_loader,
                criterion,
                max_batches=args.max_val_batches,
            )

            scheduler.step(val_loss)

            elapsed = time.time() - epoch_start

            row = {
                "epoch": global_epoch,
                "stage": stage,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "validation_images": val_count,
                "learning_rate_classifier":
                    optimizer.param_groups[-1]["lr"],
                "learning_rate_backbone":
                    (
                        optimizer.param_groups[0]["lr"]
                        if stage == "finetune"
                        else 0.0
                    ),
                **metrics,
                "epoch_seconds": elapsed,
            }

            history.append(row)

            save_history(history)
            save_graphs(history)

            print(f"Training loss: {train_loss:.6f}")
            print(f"Validation loss: {val_loss:.6f}")

            for name in CLASS_NAMES:

                print(
                    f"{name}: "
                    f"AUROC={metrics[f'{name}_AUROC']:.4f} | "
                    f"AUPRC={metrics[f'{name}_AUPRC']:.4f} | "
                    f"Positive images="
                    f"{metrics[f'{name}_Positive_Count']}"
                )

            print(f"Epoch time: {elapsed / 60:.2f} minutes")

            # Save latest model after each epoch.
            save_checkpoint(
                LAST_MODEL_PATH,
                model,
                optimizer,
                global_epoch,
                stage,
                best_val_loss,
            )

            # Limited runs are only smoke tests.
            limited_run = bool(
                args.max_train_batches or args.max_val_batches
            )

            if not limited_run:

                if val_loss < best_val_loss:

                    best_val_loss = val_loss

                    save_checkpoint(
                        BEST_MODEL_PATH,
                        model,
                        optimizer,
                        global_epoch,
                        stage,
                        best_val_loss,
                    )

                    epochs_without_improvement = 0

                    print("Best checkpoint saved.")

                else:

                    epochs_without_improvement += 1

                    print(
                        "No improvement:",
                        epochs_without_improvement,
                        "/",
                        EARLY_STOPPING_PATIENCE
                    )

                if (
                    epochs_without_improvement
                    >= EARLY_STOPPING_PATIENCE
                ):

                    print("Early stopping activated.")
                    stop_training = True
                    break

        if stop_training:
            break

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    print(f"Total time: {total_time / 60:.2f} minutes")
    print("History:", HISTORY_PATH)
    print("Graphs:", GRAPH_PATH)
    print("Latest checkpoint:", LAST_MODEL_PATH)

    if args.max_train_batches or args.max_val_batches:

        print(
            "LIMITED RUN: checkpoint is not a final trained model."
        )

    else:

        print("Best checkpoint:", BEST_MODEL_PATH)
        print("Best validation loss:", best_val_loss)

    print("\nTRAINING PIPELINE: COMPLETE")


# =========================================================
# 9. COMMAND-LINE ARGUMENTS
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="EXACT-CXR DenseNet121 training"
    )

    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=WARMUP_EPOCHS
    )

    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=FINETUNE_EPOCHS
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.warmup_epochs < 0 or args.finetune_epochs < 0:
        parser.error("Epoch counts cannot be negative.")

    if args.warmup_epochs + args.finetune_epochs == 0:
        parser.error("At least one epoch is required.")

    if args.max_train_batches < 0 or args.max_val_batches < 0:
        parser.error("Batch limits cannot be negative.")

    main(args)
