
import torch

# Model
IMAGE_SIZE = 224
NUM_CLASSES = 2

# Training
BATCH_SIZE = 8
NUM_WORKERS = 0
DEVICE = torch.device("cpu")

# Optimizer
BACKBONE_LR = 1e-5
CLASSIFIER_LR = 1e-4
WEIGHT_DECAY = 1e-4

# Training stages
WARMUP_EPOCHS = 3
FINETUNE_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 3

# Patient-level imbalance weights
POS_WEIGHT = torch.tensor([
    5.92,  # Pneumonia
    3.93   # Cardiomegaly
], dtype=torch.float32)

# Reproducibility
RANDOM_SEED = 42

# Output directories
CHECKPOINT_DIR = "outputs/checkpoints"
METRICS_DIR = "outputs/metrics"
PREDICTIONS_DIR = "outputs/predictions"

print("Training configuration loaded")
print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Positive weights:", POS_WEIGHT.tolist())
