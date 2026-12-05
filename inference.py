from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .config import CLASS_NAMES, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, MODEL_PATH


class ModelError(RuntimeError):
    """Raised when the supplied skin model cannot be used safely."""


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    alternatives: tuple[tuple[str, float], ...]


def prediction_from_logits(
    logits: Sequence[float],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Prediction:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(class_names):
        raise ModelError(
            f"Model returned {values.size} outputs; expected {len(class_names)} "
            "class scores."
        )
    if not np.isfinite(values).all():
        raise ModelError("Model returned invalid, non-finite class scores.")

    shifted = values - values.max()
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    order = sorted(range(len(class_names)), key=lambda index: (-probabilities[index], index))
    top_index = order[0]
    return Prediction(
        label=class_names[top_index],
        confidence=float(probabilities[top_index]),
        alternatives=tuple(
            (class_names[index], float(probabilities[index])) for index in order[1:4]
        ),
    )


def build_preprocessing_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )


class SkinClassifier:
    """Loads the supplied four-class EfficientNet-B0 state dictionary."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.is_file():
            raise ModelError(
                f"Skin model file was not found at {model_path}. "
                "Place best_skin_model.pth in skin_advisor\\models\\."
            )

        try:
            import torch
            from torchvision import models
        except ImportError as exc:
            raise ModelError(
                "PyTorch and torchvision are required to load the skin model."
            ) from exc

        self._torch = torch
        self._preprocess = build_preprocessing_transform()
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Sequential(
            torch.nn.Dropout(p=0.4),
            torch.nn.Linear(1280, len(CLASS_NAMES)),
        )

        try:
            state_dict = torch.load(
                model_path,
                map_location="cpu",
                weights_only=True,
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            raise ModelError(f"Unable to read the skin model: {exc}") from exc

        if not isinstance(state_dict, dict):
            raise ModelError("The skin model file does not contain a state dictionary.")

        try:
            model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, ValueError) as exc:
            raise ModelError(
                "The skin model weights do not match the configured EfficientNet-B0 "
                f"architecture: {exc}"
            ) from exc

        self._model = model.eval()

    def predict(self, image_path: str | Path) -> Prediction:
        try:
            image = Image.open(image_path).convert("RGB")
        except (OSError, ValueError) as exc:
            raise ModelError(f"Unable to read the validated skin image: {exc}") from exc

        tensor = self._preprocess(image).unsqueeze(0)
        with self._torch.inference_mode():
            logits = self._model(tensor)[0].cpu().numpy()
        return prediction_from_logits(logits)

