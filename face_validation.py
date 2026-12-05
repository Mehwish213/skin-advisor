from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import (
    MAX_CLIPPED_PIXEL_FRACTION,
    MIN_IMAGE_SIDE,
    MIN_LAPLACIAN_VARIANCE,
)


class ValidationStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class ImageValidation:
    status: ValidationStatus
    message: str


def _cascade(filename: str) -> cv2.CascadeClassifier:
    classifier = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / filename))
    if classifier.empty():
        raise RuntimeError(
            f"Local face validation could not load OpenCV's {filename} detector."
        )
    return classifier


def validate_facial_image(image_path: str | Path) -> ImageValidation:
    """Validate locally; an uncertain image must never be sent to skin inference."""
    try:
        with Image.open(image_path) as source:
            rgb = np.asarray(source.convert("RGB"))
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        return ImageValidation(
            ValidationStatus.REJECTED,
            f"Image could not be read locally ({exc}). Upload a clear JPEG or PNG.",
        )

    height, width = rgb.shape[:2]
    if min(height, width) < MIN_IMAGE_SIDE:
        return ImageValidation(
            ValidationStatus.REJECTED,
            "The image is too small to check reliably. Upload a larger cheek, nose, "
            "or full-face image.",
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < MIN_LAPLACIAN_VARIANCE:
        return ImageValidation(
            ValidationStatus.REJECTED,
            "The image appears too blurry for a reliable check. Upload a sharper image.",
        )

    dark_clipped = float(np.mean(gray <= 5))
    bright_clipped = float(np.mean(gray >= 250))
    if max(dark_clipped, bright_clipped) > MAX_CLIPPED_PIXEL_FRACTION:
        return ImageValidation(
            ValidationStatus.REJECTED,
            "The image appears too dark or overexposed. Retake it in even lighting.",
        )

    try:
        face_detector = _cascade("haarcascade_frontalface_default.xml")
        eye_detector = _cascade("haarcascade_eye.xml")
        mouth_detector = _cascade("haarcascade_smile.xml")
    except RuntimeError as exc:
        return ImageValidation(ValidationStatus.UNCERTAIN, str(exc))

    strict_faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36)
    )
    possible_faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24)
    )
    eyes = eye_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24)
    )
    mouth_cues = mouth_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=20, minSize=(24, 24)
    )

    full_face_evidence = len(strict_faces) > 0 and len(eyes) >= 2
    crop_evidence = len(eyes) >= 1 and len(mouth_cues) >= 2
    partial_face_evidence = len(possible_faces) > 0 and len(mouth_cues) >= 2
    if full_face_evidence or crop_evidence or partial_face_evidence:
        return ImageValidation(
            ValidationStatus.ACCEPTED,
            "Local facial-feature checks passed.",
        )

    return ImageValidation(
        ValidationStatus.UNCERTAIN,
        "I couldn't confidently verify that this is a cheek, nose, or full-face image. "
        "No skin prediction was run. Upload a clearer facial image or crop the facial "
        "area with more face context.",
    )

