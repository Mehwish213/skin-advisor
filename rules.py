from dataclasses import dataclass
from enum import Enum
import math

from .config import CLASS_NAMES, CONFIDENCE_THRESHOLD, SEVERE_PAIN_THRESHOLD
from .inference import Prediction


class AssessmentStatus(str, Enum):
    READY = "ready"
    UNCERTAIN = "uncertain"
    CONFLICT = "conflict"
    URGENT = "urgent"


@dataclass(frozen=True)
class SkinContext:
    skin_type: str = "Not sure"
    symptoms: tuple[str, ...] = ()
    pain_severity: int = 0
    duration: str = "Not sure"
    serious_symptoms: tuple[str, ...] = ()


@dataclass(frozen=True)
class Assessment:
    status: AssessmentStatus
    message: str
    may_recommend_products: bool


_SYMPTOMS_BY_CLASS = {
    "Acne": frozenset({"acne-like spots", "redness"}),
    "Eczema": frozenset({"itching", "dryness/flaking", "redness"}),
    "Normal Skin": frozenset(),
    "Pigmentation": frozenset({"dark patches"}),
}


def assess_context_safety(context: SkinContext) -> Assessment | None:
    serious_reasons = list(context.serious_symptoms)
    if context.pain_severity >= SEVERE_PAIN_THRESHOLD:
        serious_reasons.append("severe pain")
    if not serious_reasons:
        return None

    reason_text = ", ".join(dict.fromkeys(serious_reasons))
    return Assessment(
        AssessmentStatus.URGENT,
        f"Serious symptom(s) reported: {reason_text}. Do not use product suggestions "
        "from this tool; seek prompt professional care. For trouble breathing or "
        "swelling near the eyes/face, seek emergency help now.",
        False,
    )


def assess_prediction(
    prediction: Prediction,
    context: SkinContext,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> Assessment:
    safety_assessment = assess_context_safety(context)
    if safety_assessment is not None:
        return safety_assessment

    if (
        prediction.label not in CLASS_NAMES
        or not math.isfinite(prediction.confidence)
        or not 0.0 <= prediction.confidence <= 1.0
        or prediction.confidence < confidence_threshold
    ):
        return Assessment(
            AssessmentStatus.UNCERTAIN,
            "The model result is low-confidence or unclear. No product suggestions "
            "are shown; consider asking a dermatologist for guidance.",
            False,
        )

    selected_symptoms = {symptom.casefold() for symptom in context.symptoms}
    expected_symptoms = {
        symptom.casefold() for symptom in _SYMPTOMS_BY_CLASS[prediction.label]
    }
    if selected_symptoms and not selected_symptoms.intersection(expected_symptoms):
        return Assessment(
            AssessmentStatus.CONFLICT,
            "The selected symptoms do not align with the model's broad image category. "
            "This tool cannot resolve that disagreement, so no product suggestions "
            "are shown.",
            False,
        )

    return Assessment(
        AssessmentStatus.READY,
        "This is a model category estimate for decision support, not a confirmed "
        "medical diagnosis.",
        True,
    )

