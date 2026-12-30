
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
from src.dataloaders_exp12 import train_loader, val_loader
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

CHECKPOINT_DIR = Path("outputs/checkpoints/seed_ensembles_asl/exactnet_asl_seed42")
METRICS_DIR = Path("outputs/metrics/seed_ensembles_asl/exactnet_asl_seed42")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_exactnet_asl.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "last_exactnet_asl.pth"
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


class AsymmetricLoss(nn.Module):
    """Asymmetric Focal Loss for multi-label (Ridnik et al., 2021).

    Positives: focal-style term with gamma_pos.
    Negatives: probability shifted by margin m and down-weighted by
    gamma_neg, suppressing easy-negative gradients (suitable for weak/noisy
    negative labels). No pos_weight -- imbalance handled by focusing.
    """

    def __init__(self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-6):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        xs_pos = logits
        xs_neg = logits
        xs_pos = torch.sigmoid(xs_pos)
        xs_neg = torch.sigmoid(xs_neg)
        xs_pos = torch.clamp(xs_pos, self.eps, 1 - self.eps)
        xs_neg = torch.clamp(xs_neg, self.eps, 1 - self.eps)
        # asymmetric clipping of negative probabilities
        xs_neg = (xs_neg + self.clip).clamp(max=1 - self.eps)
        los_pos = targets * torch.log(xs_pos) * (1 - xs_pos) ** self.gamma_pos
        los_neg = (1 - targets) * torch.log(1 - xs_neg) * xs_neg ** self.gamma_neg
        loss = los_pos + los_neg
        return -loss.mean()


def selection_score(metrics):
    """Validation selection score: mean AUROC over both diseases.

    NaN-safe: if a class AUROC is NaN (e.g. tiny partial batch), treat
    missing class as 0.5 so scoring never crashes; full runs unaffected.
    """
    vals = []
    for name in CLASS_NAMES:
        v = metrics.get(f"{name}_AUROC", float("nan"))
        vals.append(0.5 if v != v else float(v))  # NaN check
    return float(np.mean(vals))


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
    scheduler=None,
    run_metadata=None,
    epochs_without_improvement=0,
):
    checkpoint = {
        "epoch": epoch,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "best_val_loss": best_val_loss,
        "class_names": CLASS_NAMES,
        "image_size": 224,
        "random_seed": RANDOM_SEED,
        "positive_weights": POS_WEIGHT.tolist(),
        "run_metadata": run_metadata,
        "epochs_without_improvement": epochs_without_improvement,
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


def load_history(path):
    """Load existing history rows (for --resume) with numeric conversion."""
    rows = []
    if not Path(path).exists():
        return rows

    int_cols = {
        "epoch", "validation_images",
        "Pneumonia_Positive_Count", "Cardiomegaly_Positive_Count",
    }
    with open(path, newline="") as file:
        for raw in csv.DictReader(file):
            row = {}
            for key, val in raw.items():
                if key == "stage":
                    row[key] = val
                elif key in int_cols:
                    row[key] = int(float(val))
                else:
                    row[key] = float(val)
            rows.append(row)
    return rows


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

    global HISTORY_PATH, GRAPH_PATH, LAST_MODEL_PATH
    global BEST_MODEL_PATH, CHECKPOINT_DIR, METRICS_DIR

    run_seed = int(getattr(args, "seed", RANDOM_SEED))
    set_seed(run_seed)

    # Per-seed output isolation (Exp14 clean-label ASL seed members).
    CHECKPOINT_DIR = CHECKPOINT_DIR.parent / f"exactnet_asl_seed{run_seed}"
    METRICS_DIR = METRICS_DIR.parent / f"exactnet_asl_seed{run_seed}"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_PATH = CHECKPOINT_DIR / BEST_MODEL_PATH.name
    LAST_MODEL_PATH = CHECKPOINT_DIR / LAST_MODEL_PATH.name
    HISTORY_PATH = METRICS_DIR / HISTORY_PATH.name
    GRAPH_PATH = METRICS_DIR / GRAPH_PATH.name
    run_metadata_seed = run_seed

    # Limited (smoke-test) runs must never overwrite real experiment outputs.
    is_limited_run = bool(args.max_train_batches or args.max_val_batches)
    run_metadata = {**vars(args), "limited_run": is_limited_run}

    if is_limited_run:
        HISTORY_PATH = HISTORY_PATH.with_name("training_history_smoke.csv")
        GRAPH_PATH = GRAPH_PATH.with_name("training_curves_smoke.png")
        LAST_MODEL_PATH = LAST_MODEL_PATH.with_name(
            "last_exactnet_asl_smoke.pth"
        )
        print("LIMITED/SMOKE RUN: outputs redirected to *_smoke files.")

    print("=" * 60)
    print("EXACT-CXR DENSENET121 TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Batch size:", train_loader.batch_size)
    print("Positive weights:", POS_WEIGHT.tolist())

    if args.resume and is_limited_run:
        raise SystemExit("--resume requires a full (non-limited) run.")

    resume_stage = None
    resume_epoch = 0
    resume_opt_state = None
    resume_sched_state = None
    resume_counter = 0
    if args.resume:
        run_metadata["resumed_from"] = str(args.resume)
        run_metadata["resumed_from_epoch"] = None  # filled below

    model = create_model(pretrained=not bool(args.resume)).to(DEVICE)

    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)

    history = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    global_epoch = 0
    stop_training = False

    if args.resume:
        ckpt = torch.load(args.resume, map_location=DEVICE,
                          weights_only=False)
        meta = ckpt.get("run_metadata") or {}
        if meta.get("limited_run"):
            raise SystemExit("Cannot resume from a limited/smoke checkpoint.")
        if (meta.get("warmup_epochs") != args.warmup_epochs
                or meta.get("finetune_epochs") != args.finetune_epochs):
            raise SystemExit(
                "Resume stage epochs must match the original run: "
                f"checkpoint={meta.get('warmup_epochs')}/"
                f"{meta.get('finetune_epochs')} args="
                f"{args.warmup_epochs}/{args.finetune_epochs}"
            )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        resume_stage = ckpt["stage"]
        resume_epoch = int(ckpt["epoch"])
        resume_opt_state = ckpt.get("optimizer_state_dict")
        resume_sched_state = ckpt.get("scheduler_state_dict")
        best_val_loss = float(ckpt["best_val_loss"])
        global_epoch = resume_epoch
        run_metadata["resumed_from_epoch"] = resume_epoch
        history = load_history(HISTORY_PATH)
        if "epochs_without_improvement" in ckpt:
            resume_counter = int(ckpt["epochs_without_improvement"])
        elif resume_stage == "finetune" and history:
            best_ep = min(history, key=lambda r: r["val_loss"])["epoch"]
            resume_counter = resume_epoch - max(best_ep,
                                                 args.warmup_epochs)
        print(f"RESUMED from {args.resume}: epoch={resume_epoch} "
              f"stage={resume_stage} best_val_loss={best_val_loss:.6f} "
              f"counter={resume_counter} history_rows={len(history)}")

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

        stage_order = ["warmup", "finetune"]
        if (resume_stage is not None
                and stage_order.index(stage)
                < stage_order.index(resume_stage)):
            continue

        if stage == "warmup":

            print("\nSTAGE 1: FROZEN BACKBONE WARM-UP")

            freeze_backbone(model)

            optimizer = torch.optim.AdamW(
                model.classifier.parameters(),
                lr=CLASSIFIER_LR,
                weight_decay=WEIGHT_DECAY
            )

            if resume_stage == stage and resume_opt_state is not None:
                optimizer.load_state_dict(resume_opt_state)

        else:

            print("\nSTAGE 2: FULL NETWORK FINE-TUNING")

            # Reset early stopping at the beginning of fine-tuning
            # (unless resuming mid-fine-tune, where counter is restored).
            if resume_stage != stage:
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

            if resume_stage == stage and resume_opt_state is not None:
                optimizer.load_state_dict(resume_opt_state)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=1
        )

        if resume_stage == stage and resume_sched_state is not None:
            scheduler.load_state_dict(resume_sched_state)
        if resume_stage == stage:
            epochs_without_improvement = resume_counter

        start_stage_epoch = 1
        if resume_stage == stage:
            completed_before = (
                0 if stage == "warmup" else args.warmup_epochs
            )
            start_stage_epoch = resume_epoch - completed_before + 1
        if start_stage_epoch > stage_epochs:
            continue

        for stage_epoch in range(start_stage_epoch, stage_epochs + 1):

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

            # Record LRs actually used this epoch, before scheduler step.
            lr_classifier_used = optimizer.param_groups[-1]["lr"]
            lr_backbone_used = (
                optimizer.param_groups[0]["lr"]
                if stage == "finetune"
                else 0.0
            )

            scheduler.step(val_loss)

            elapsed = time.time() - epoch_start

            row = {
                "epoch": global_epoch,
                "stage": stage,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "validation_images": val_count,
                "learning_rate_classifier": lr_classifier_used,
                "learning_rate_backbone": lr_backbone_used,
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

            # Selection by mean validation AUROC (Exp11 change), not
            # weighted loss. best_val_loss field stores -score for
            # backward-compatible checkpoint reading (lower = better).
            cur_score = selection_score(metrics)
            best_score_ref = -best_val_loss

            # Update best tracking BEFORE saving last, so the stored
            # best_val_loss in last checkpoint is current (not stale).
            # Early stopping counts only during fine-tuning; warmup
            # non-improvement is logged but never aborts the pipeline.
            if not is_limited_run:

                if cur_score > best_score_ref:

                    best_val_loss = -cur_score

                    save_checkpoint(
                        BEST_MODEL_PATH,
                        model,
                        optimizer,
                        global_epoch,
                        stage,
                        best_val_loss,
                        scheduler=scheduler,
                        run_metadata=run_metadata,
                        epochs_without_improvement=0,
                    )

                    epochs_without_improvement = 0

                    print("Best checkpoint saved.")

                elif stage == "finetune":

                    epochs_without_improvement += 1

                    print(
                        "No improvement:",
                        epochs_without_improvement,
                        "/",
                        EARLY_STOPPING_PATIENCE
                    )

                else:

                    print(
                        "No improvement during warmup "
                        "(early stopping inactive)."
                    )

            # Save latest model after each epoch.
            save_checkpoint(
                LAST_MODEL_PATH,
                model,
                optimizer,
                global_epoch,
                stage,
                best_val_loss,
                scheduler=scheduler,
                run_metadata=run_metadata,
                epochs_without_improvement=epochs_without_improvement,
            )

            if (
                not is_limited_run
                and stage == "finetune"
                and epochs_without_improvement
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

    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to a full-run checkpoint to resume from "
             "(same stage epochs required; history is appended)."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for this run (default: config seed)."
    )

    args = parser.parse_args()

    if args.warmup_epochs < 0 or args.finetune_epochs < 0:
        parser.error("Epoch counts cannot be negative.")

    if args.warmup_epochs + args.finetune_epochs == 0:
        parser.error("At least one epoch is required.")

    if args.max_train_batches < 0 or args.max_val_batches < 0:
        parser.error("Batch limits cannot be negative.")

    main(args)
