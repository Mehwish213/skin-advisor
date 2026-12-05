from functools import lru_cache
from html import escape

from .catalog import ProductCatalog, ProductCatalogError
from .config import (
    CATALOG_PATH,
    CLASS_VALIDATION_METRICS,
    CONFIDENCE_THRESHOLD,
    VALIDATION_ACCURACY,
    VALIDATION_MACRO_F1,
    VALIDATION_SAMPLES,
    VALIDATION_WEIGHTED_F1,
)
from .face_validation import ValidationStatus, validate_facial_image
from .inference import ModelError, Prediction, SkinClassifier
from .rules import (
    AssessmentStatus,
    SkinContext,
    assess_context_safety,
    assess_prediction,
)


@lru_cache(maxsize=1)
def _classifier() -> SkinClassifier:
    return SkinClassifier()


def _context_summary(context: SkinContext) -> str:
    symptoms = ", ".join(context.symptoms) if context.symptoms else "None selected"
    return (
        f"Skin type: {context.skin_type}; symptoms: {symptoms}; "
        f"pain severity: {context.pain_severity}/10; duration: {context.duration}."
    )


def _render_product(product) -> str:
    details = [escape(product.brand) if product.brand else ""]
    if product.price_usd is not None:
        details.append(f"${product.price_usd:,.2f}")
    if product.rating is not None:
        review_text = (
            f" ({product.reviews:g} catalog reviews)"
            if product.reviews is not None
            else ""
        )
        details.append(f"Catalog rating {product.rating:g}{review_text}")
    detail_line = " · ".join(item for item in details if item)
    return (
        "<li><strong>"
        + escape(product.name)
        + "</strong>"
        + (f"<br><small>{detail_line}</small>" if detail_line else "")
        + "<br>"
        + escape(product.reason)
        + (
            "<br><small>"
            + escape(" ".join(product.catalog_notes))
            + "</small>"
            if product.catalog_notes
            else ""
        )
        + "</li>"
    )


def _render_report(
    prediction: Prediction,
    context: SkinContext,
    assessment,
    products=(),
    catalog_error: str | None = None,
) -> str:
    confidence = f"{prediction.confidence * 100:.1f}%"
    class_metrics = ", ".join(
        f"{label} P {scores['precision']:.2f}/R {scores['recall']:.2f}/"
        f"F1 {scores['f1']:.2f} (n={scores['support']})"
        for label, scores in CLASS_VALIDATION_METRICS.items()
    )
    predicted_class_precision = CLASS_VALIDATION_METRICS[prediction.label]["precision"]
    parts = [
        "<h3>Skin Advisor report</h3>",
        f"<p><strong>Model category estimate:</strong> {escape(prediction.label)} "
        f"(softmax score: {confidence})</p>",
        f"<p>{escape(assessment.message)}</p>",
        f"<p><strong>Context:</strong> {escape(_context_summary(context))}</p>",
        "<p><strong>Notebook validation reference:</strong> "
        f"{VALIDATION_ACCURACY * 100:.2f}% accuracy, "
        f"macro-F1 {VALIDATION_MACRO_F1:.2f}, "
        f"weighted-F1 {VALIDATION_WEIGHTED_F1:.2f} on "
        f"{VALIDATION_SAMPLES} validation images. "
        "Per-class precision/recall/F1: "
        + escape(class_metrics)
        + ". These are dataset-level metrics, not this image's accuracy.</p>",
        "<p><strong>Validation precision for this predicted class:</strong> "
        f"{predicted_class_precision * 100:.1f}% on the notebook validation set "
        "(not an individual-image probability).</p>",
    ]

    if assessment.status == AssessmentStatus.UNCERTAIN:
        alternatives = ", ".join(
            f"{label} ({score * 100:.1f}%)"
            for label, score in prediction.alternatives
        )
        if alternatives:
            parts.append(
                f"<p><strong>Other model outputs:</strong> {escape(alternatives)}</p>"
            )

    if assessment.may_recommend_products:
        if catalog_error:
            parts.extend(
                [
                    "<h4>Product catalog</h4>",
                    f"<p>No product suggestions: {escape(catalog_error)}</p>",
                ]
            )
        elif products:
            parts.extend(
                [
                    "<h4>Best match from the available catalog</h4>",
                    (
                        "<p>Skin type is unknown; these match catalog concern "
                        "highlights but are not personalized for skin-type "
                        "suitability.</p>"
                        if context.skin_type == "Not sure"
                        else ""
                    ),
                    "<ul>",
                    *(_render_product(product) for product in products),
                    "</ul>",
                    "<p>Check the ingredient list and consider a patch test; "
                    "catalog matches are not medical advice.</p>",
                ]
            )
        else:
            parts.extend(
                [
                    "<h4>Product catalog</h4>",
                    "<p>No products matched the available catalog fields for this "
                    "category and selected skin type.</p>",
                ]
            )

    parts.append(
        "<hr><small>The softmax score is not a calibrated probability or a "
        "guarantee the category is correct. Validation metrics describe the "
        "notebook's held-out set, not this image. This tool is informational, "
        "not a diagnosis or substitute for a "
        "dermatologist. Images and context are processed locally and are not sent "
        "to external services.</small>"
    )
    return "\n".join(parts)


def analyze(
    image_path,
    skin_type,
    symptoms,
    pain_severity,
    duration,
    serious_symptoms,
):
    context = SkinContext(
        skin_type=skin_type or "Not sure",
        symptoms=tuple(symptoms or ()),
        pain_severity=int(pain_severity or 0),
        duration=duration or "Not sure",
        serious_symptoms=tuple(serious_symptoms or ()),
    )

    urgent = assess_context_safety(context)
    if urgent is not None:
        return (
            "<h3>Safety notice</h3><p>"
            + escape(urgent.message)
            + "</p><small>Informational only; not a substitute for a dermatologist.</small>"
        )

    if not image_path:
        return (
            "<p>Please upload a cheek, nose, or full-face image. "
            "No skin prediction was run.</p>"
        )

    validation = validate_facial_image(image_path)
    if validation.status != ValidationStatus.ACCEPTED:
        return (
            "<h3>Image not analyzed</h3><p>"
            + escape(validation.message)
            + "</p><small>No skin-model inference was run. Images are checked "
            "locally.</small>"
        )

    try:
        prediction = _classifier().predict(image_path)
    except ModelError as exc:
        return "<p><strong>Skin model error:</strong> " + escape(str(exc)) + "</p>"

    assessment = assess_prediction(prediction, context, CONFIDENCE_THRESHOLD)
    products = ()
    catalog_error = None
    if assessment.may_recommend_products:
        try:
            products = ProductCatalog(CATALOG_PATH).recommend(
                prediction.label,
                context.skin_type,
            )
        except ProductCatalogError as exc:
            catalog_error = str(exc)
    return _render_report(
        prediction,
        context,
        assessment,
        products=products,
        catalog_error=catalog_error,
    )


def create_demo():
    import gradio as gr

    with gr.Blocks(
        title="Glowra AI · Skin Advisor",
        analytics_enabled=False,
    ) as demo:
        gr.Markdown(
            "# Glowra AI · Skin Advisor\n"
            "Upload a cheek, nose, or full-face image and provide optional context. "
            "The image gate, model, and catalog run locally; no external APIs are used."
        )
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="filepath", label="Facial skin image")
                skin_type_input = gr.Dropdown(
                    choices=[
                        "Not sure",
                        "Oily",
                        "Dry",
                        "Combination",
                        "Normal",
                        "Sensitive",
                    ],
                    value="Not sure",
                    label="Skin type",
                )
                symptoms_input = gr.CheckboxGroup(
                    choices=[
                        "acne-like spots",
                        "itching",
                        "dryness/flaking",
                        "dark patches",
                        "redness",
                    ],
                    label="Symptoms (optional)",
                )
                pain_input = gr.Slider(
                    minimum=0,
                    maximum=10,
                    step=1,
                    value=0,
                    label="Pain severity (0–10)",
                )
                duration_input = gr.Dropdown(
                    choices=[
                        "Not sure",
                        "Less than 1 week",
                        "1–4 weeks",
                        "More than 4 weeks",
                    ],
                    value="Not sure",
                    label="Symptom duration",
                )
                serious_input = gr.CheckboxGroup(
                    choices=[
                        "Trouble breathing",
                        "Rapidly worsening symptoms",
                        "Fever with a spreading rash",
                        "Swelling near eyes/face",
                    ],
                    label="Serious symptoms",
                )
                submit = gr.Button("Review image", variant="primary")
            with gr.Column():
                output = gr.Markdown(
                    "### Report\nResults will appear here after local image validation."
                )

        submit.click(
            fn=analyze,
            inputs=[
                image_input,
                skin_type_input,
                symptoms_input,
                pain_input,
                duration_input,
                serious_input,
            ],
            outputs=output,
        )
    return demo


if __name__ == "__main__":
    create_demo().launch(server_name="127.0.0.1", share=False)

