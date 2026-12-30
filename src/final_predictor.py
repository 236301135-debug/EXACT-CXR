"""
EXACT-CXR - FINAL PREDICTOR (Ensemble E, official pre-selected).

Ensemble E = equal mean of 8 checkpoints (Exp06/07/08/09 best+last).
Selected on validation BEFORE any test evaluation (see FINAL_REPORT.md).
This module is the deployable inference path: load once, predict per image.

Usage:
    from src.final_predictor import load_final_ensemble, predict_image

    ensemble = load_final_ensemble()          # loads 8 checkpoints
    probs = ensemble.predict(image_tensor)    # tensor (1,3,224,224) or (N,3,224,224)
    # probs: numpy array (N,2) -> [Pneumonia, Cardiomegaly] probabilities

Images must be preprocessed exactly as in training
(src.augmentation.eval_transform: grayscale -> resize-pad 224 -> RGB ->
tensor -> ImageNet normalization).

NOTE: research prototype only. Probabilities are scores from weak-label
training and are NOT calibrated clinical risks or diagnoses.
"""
from pathlib import Path

import numpy as np
import torch

from src.model import create_model as create_baseline
from src.model_experiment05 import create_model as create_exactnet_v1
from src.model_experiment08 import create_model as create_exactnet_relu
# Final inference is CPU-deployable and avoids importing training config side effects.
DEVICE = torch.device("cpu")

def _resolve(deploy_name, full_rel):
    """Prefer weights-only deploy copy (models_deploy/, GitHub-safe)."""
    from pathlib import Path as _P

    deploy = _P("models_deploy") / deploy_name
    return str(deploy) if deploy.exists() else full_rel


MEMBERS = [
    ("exactnet_v1", _resolve("exp06_best.pth", "outputs/checkpoints/experiment_06/best_exactnet_v1.pth")),
    ("exactnet_v1", _resolve("exp06_last.pth", "outputs/checkpoints/experiment_06/last_exactnet_v1.pth")),
    ("densenet121_baseline", _resolve("exp07_best.pth", "outputs/checkpoints/experiment_07/best_densenet121.pth")),
    ("densenet121_baseline", _resolve("exp07_last.pth", "outputs/checkpoints/experiment_07/last_densenet121.pth")),
    ("exactnet_relu", _resolve("exp08_best.pth", "outputs/checkpoints/experiment_08/best_exactnet_relu.pth")),
    ("exactnet_relu", _resolve("exp08_last.pth", "outputs/checkpoints/experiment_08/last_exactnet_relu.pth")),
    ("exactnet_v1", _resolve("exp09_best.pth", "outputs/checkpoints/experiment_09/best_exactnet_unc.pth")),
    ("exactnet_v1", _resolve("exp09_last.pth", "outputs/checkpoints/experiment_09/last_exactnet_unc.pth")),
]
FACTORIES = {
    "exactnet_v1": create_exactnet_v1,
    "exactnet_relu": create_exactnet_relu,
    "densenet121_baseline": create_baseline,
}
CLASS_NAMES = ["Pneumonia", "Cardiomegaly"]


class FinalEnsembleE:
    def __init__(self, members=None, device=DEVICE):
        self.device = device
        self.models = []
        for arch, path in (members or MEMBERS):
            if not Path(path).exists():
                raise FileNotFoundError(f"Final ensemble member missing: {path}")
            ckpt = torch.load(path, map_location=device, weights_only=False)
            model = FACTORIES[arch](pretrained=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.to(device).eval()
            self.models.append(model)

    @torch.no_grad()
    def predict(self, images):
        """images: torch tensor (N,3,224,224). Returns (N,2) numpy probs."""
        if images.dim() == 3:
            images = images.unsqueeze(0)
        images = images.to(self.device)
        acc = None
        for model in self.models:
            p = torch.sigmoid(model(images)).detach().cpu().numpy()
            acc = p if acc is None else acc + p
        return acc / len(self.models)


def load_final_ensemble(members=None, device=DEVICE):
    return FinalEnsembleE(members=members, device=device)


def predict_image(ensemble, image_tensor):
    """Single preprocessed image tensor -> dict of probabilities."""
    probs = ensemble.predict(image_tensor)[0]
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}


if __name__ == "__main__":
    ens = load_final_ensemble()
    dummy = torch.randn(2, 3, 224, 224)
    out = ens.predict(dummy)
    print("members:", len(ens.models))
    print("output shape:", out.shape)
    print("finite:", bool(np.isfinite(out).all()))
    print("range ok:", bool(((out >= 0) & (out <= 1)).all()))
    assert out.shape == (2, 2)
    print("FINAL PREDICTOR CHECK: PASSED")
