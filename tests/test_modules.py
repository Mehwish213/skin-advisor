import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from skin_advisor.catalog import ProductCatalog, ProductCatalogError
from skin_advisor.config import CLASS_NAMES
from skin_advisor.face_validation import ValidationStatus, validate_facial_image
from skin_advisor.inference import (
    ModelError,
    Prediction,
    SkinClassifier,
    build_preprocessing_transform,
    prediction_from_logits,
)
from skin_advisor.rules import (
    AssessmentStatus,
    SkinContext,
    assess_prediction,
)


class InferenceTests(unittest.TestCase):
    def test_each_output_index_maps_to_the_configured_class_order(self):
        self.assertEqual(
            CLASS_NAMES,
            ("Acne", "Eczema", "Normal Skin", "Pigmentation"),
        )
        for index, expected_label in enumerate(CLASS_NAMES):
            logits = [-5.0] * len(CLASS_NAMES)
            logits[index] = 5.0
            with self.subTest(index=index):
                self.assertEqual(prediction_from_logits(logits).label, expected_label)

    def test_wrong_output_count_is_rejected(self):
        with self.assertRaises(ModelError):
            prediction_from_logits([0.0, 1.0, 2.0])

    def test_missing_model_is_reported(self):
        with self.assertRaisesRegex(ModelError, "not found"):
            SkinClassifier(Path("missing-model.pth"))

    def test_preprocessing_matches_training_notebook(self):
        image = Image.new("RGB", (18, 12), (255, 0, 127))
        tensor = build_preprocessing_transform()(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertAlmostEqual(float(tensor[0, 0, 0]), (1 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(float(tensor[1, 0, 0]), (0 - 0.456) / 0.224, places=5)
        self.assertAlmostEqual(
            float(tensor[2, 0, 0]),
            (127 / 255 - 0.406) / 0.225,
            places=5,
        )


class RuleTests(unittest.TestCase):
    def test_low_confidence_does_not_allow_products(self):
        result = assess_prediction(
            Prediction("Acne", 0.55, (("Eczema", 0.2),)),
            SkinContext(symptoms=("acne-like spots",)),
        )
        self.assertEqual(result.status, AssessmentStatus.UNCERTAIN)
        self.assertFalse(result.may_recommend_products)

    def test_conflicting_context_does_not_allow_products(self):
        result = assess_prediction(
            Prediction("Acne", 0.9, ()),
            SkinContext(symptoms=("dark patches",)),
        )
        self.assertEqual(result.status, AssessmentStatus.CONFLICT)
        self.assertFalse(result.may_recommend_products)

    def test_serious_symptoms_override_confident_prediction(self):
        result = assess_prediction(
            Prediction("Acne", 0.99, ()),
            SkinContext(serious_symptoms=("Trouble breathing",)),
        )
        self.assertEqual(result.status, AssessmentStatus.URGENT)
        self.assertFalse(result.may_recommend_products)

    def test_severe_pain_blocks_products(self):
        result = assess_prediction(
            Prediction("Normal Skin", 0.99, ()),
            SkinContext(pain_severity=8),
        )
        self.assertEqual(result.status, AssessmentStatus.URGENT)
        self.assertFalse(result.may_recommend_products)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "products.csv"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_rows(self, rows):
        fields = [
            "product_name",
            "brand_name",
            "rating",
            "reviews",
            "price_usd",
            "highlights",
            "primary_category",
            "ingredients",
        ]
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_concern_and_skin_type_match_uses_catalog_highlights(self):
        self._write_rows(
            [
                {
                    "product_name": "Acne Facial Cleanser",
                    "brand_name": "Catalog Brand",
                    "rating": "4.5",
                    "reviews": "20",
                    "price_usd": "18",
                    "highlights": "['Good for: Acne/Blemishes', 'Best for Oily Skin']",
                    "primary_category": "Skincare",
                },
                {
                    "product_name": "Acne Body Wash",
                    "brand_name": "Other Brand",
                    "rating": "5",
                    "reviews": "100",
                    "price_usd": "12",
                    "highlights": "['Good for: Acne/Blemishes', 'Best for Oily Skin']",
                    "primary_category": "Bath & Body",
                },
            ]
        )
        matches = ProductCatalog(self.path).recommend("Acne", "Oily")
        self.assertEqual([item.name for item in matches], ["Acne Facial Cleanser"])
        self.assertIn("Good for: Acne/Blemishes", matches[0].reason)
        self.assertIn("Best for Oily Skin", matches[0].reason)

    def test_no_catalog_match_returns_no_products(self):
        self._write_rows(
            [
                {
                    "product_name": "Gentle Facial Cleanser",
                    "brand_name": "Catalog Brand",
                    "rating": "4.0",
                    "reviews": "5",
                    "price_usd": "20",
                    "highlights": "['Best for Dry Skin']",
                    "primary_category": "Skincare",
                }
            ]
        )
        self.assertEqual(ProductCatalog(self.path).recommend("Acne", "Dry"), ())

    def test_explicit_concern_highlight_ranks_above_name_only_match(self):
        self._write_rows(
            [
                {
                    "product_name": "Acne Facial Cleanser",
                    "brand_name": "Name Match",
                    "rating": "5.0",
                    "reviews": "100",
                    "price_usd": "18",
                    "highlights": "['Best for Oily Skin']",
                    "primary_category": "Skincare",
                },
                {
                    "product_name": "Daily Face Cleanser",
                    "brand_name": "Highlight Match",
                    "rating": "4.0",
                    "reviews": "20",
                    "price_usd": "18",
                    "highlights": "['Good for: Acne/Blemishes']",
                    "primary_category": "Skincare",
                },
            ]
        )
        matches = ProductCatalog(self.path).recommend("Acne", "Not sure")
        self.assertEqual(matches[0].brand, "Highlight Match")

    def test_ranking_shrinks_tiny_review_counts_toward_catalog_average(self):
        self._write_rows(
            [
                {
                    "product_name": "Acne Facial Cleanser",
                    "brand_name": "One Review",
                    "rating": "5.0",
                    "reviews": "1",
                    "price_usd": "18",
                    "highlights": "['Good for: Acne/Blemishes']",
                    "primary_category": "Skincare",
                },
                {
                    "product_name": "Daily Face Cleanser",
                    "brand_name": "Many Reviews",
                    "rating": "4.7",
                    "reviews": "100",
                    "price_usd": "18",
                    "highlights": "['Good for: Acne/Blemishes']",
                    "primary_category": "Skincare",
                },
                {
                    "product_name": "Unrelated Product",
                    "brand_name": "Catalog Baseline",
                    "rating": "4.0",
                    "reviews": "100",
                    "price_usd": "18",
                    "highlights": "[]",
                    "primary_category": "Skincare",
                },
            ]
        )
        matches = ProductCatalog(self.path).recommend("Acne", "Not sure")
        self.assertEqual(matches[0].brand, "Many Reviews")

    def test_pigmentation_ranks_catalog_highlighted_spf_match_first(self):
        self._write_rows(
            [
                {
                    "product_name": "Dark Spot Face Serum",
                    "brand_name": "Serum",
                    "rating": "5.0",
                    "reviews": "100",
                    "price_usd": "30",
                    "highlights": "['Good for: Dark spots']",
                    "primary_category": "Skincare",
                },
                {
                    "product_name": "Dark Spot Face Sunscreen",
                    "brand_name": "Sun Protection",
                    "rating": "4.0",
                    "reviews": "100",
                    "price_usd": "30",
                    "highlights": "['Good for: Dark spots', 'SPF 30']",
                    "primary_category": "Skincare",
                },
            ]
        )
        matches = ProductCatalog(self.path).recommend("Pigmentation", "Not sure")
        self.assertEqual(matches[0].brand, "Sun Protection")
        self.assertIn("SPF 30", matches[0].reason)

    def test_match_exposes_only_ingredient_cues_present_in_catalog(self):
        self._write_rows(
            [
                {
                    "product_name": "Dark Spot Face Cream",
                    "brand_name": "Catalog Brand",
                    "rating": "4.0",
                    "reviews": "12",
                    "price_usd": "20",
                    "highlights": "['Good for: Dark spots']",
                    "primary_category": "Skincare",
                    "ingredients": "['Water', 'Niacinamide', 'Fragrance (Parfum)']",
                }
            ]
        )
        match = ProductCatalog(self.path).recommend("Pigmentation")[0]
        self.assertIn("niacinamide", " ".join(match.catalog_notes))
        self.assertIn("fragrance", " ".join(match.catalog_notes))

    def test_normal_skin_requires_an_explicit_skin_type_match(self):
        self._write_rows(
            [
                {
                    "product_name": "Daily Face Moisturizer",
                    "brand_name": "Catalog Brand",
                    "rating": "4.0",
                    "reviews": "5",
                    "price_usd": "20",
                    "highlights": "['Best for Normal Skin']",
                    "primary_category": "Skincare",
                }
            ]
        )
        self.assertEqual(ProductCatalog(self.path).recommend("Normal Skin"), ())

    def test_missing_catalog_is_reported(self):
        with self.assertRaisesRegex(ProductCatalogError, "not found"):
            ProductCatalog(Path(self.temp_dir.name) / "missing.csv")

    def test_unusable_catalog_columns_are_reported(self):
        self.path.write_text("name,category\nProduct,Skincare\n", encoding="utf-8")
        with self.assertRaisesRegex(ProductCatalogError, "missing required columns"):
            ProductCatalog(self.path)


class AppGateTests(unittest.TestCase):
    def test_report_distinguishes_softmax_score_from_validation_metrics(self):
        from skin_advisor.app import _render_report

        report = _render_report(
            Prediction("Eczema", 0.9321, (("Acne", 0.02),)),
            SkinContext(),
            assess_prediction(
                Prediction("Eczema", 0.9321, (("Acne", 0.02),)),
                SkinContext(),
            ),
        )
        self.assertIn("softmax score: 93.2%", report)
        self.assertIn("81.98% accuracy", report)
        self.assertIn("Validation precision for this predicted class", report)
        self.assertIn("not an individual-image probability", report)

    def test_unverified_image_never_calls_skin_model(self):
        from skin_advisor import app
        from skin_advisor.face_validation import ImageValidation, ValidationStatus

        uncertain = ImageValidation(
            ValidationStatus.UNCERTAIN,
            "Face could not be verified.",
        )
        with (
            patch.object(app, "validate_facial_image", return_value=uncertain),
            patch.object(app, "_classifier") as classifier,
        ):
            report = app.analyze(
                "arm.jpg",
                "Not sure",
                (),
                0,
                "Not sure",
                (),
            )
        classifier.assert_not_called()
        self.assertIn("No skin-model inference was run", report)

    def test_serious_symptom_skips_image_model_and_catalog(self):
        from skin_advisor import app

        with (
            patch.object(app, "validate_facial_image") as validator,
            patch.object(app, "_classifier") as classifier,
        ):
            report = app.analyze(
                "face.jpg",
                "Not sure",
                (),
                0,
                "Not sure",
                ("Trouble breathing",),
            )
        validator.assert_not_called()
        classifier.assert_not_called()
        self.assertIn("seek prompt professional care", report)


class ImageQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "sample.png"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_blurry_image_is_rejected_before_face_inference(self):
        Image.new("RGB", (256, 256), (170, 140, 120)).save(self.path)
        result = validate_facial_image(self.path)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertIn("blurry", result.message)

    def test_extreme_underexposure_is_rejected(self):
        pattern = np.indices((256, 256)).sum(axis=0) % 2
        dark = np.where(pattern, 0, 5).astype(np.uint8)
        Image.fromarray(np.repeat(dark[:, :, None], 3, axis=2)).save(self.path)
        result = validate_facial_image(self.path)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertIn("dark or overexposed", result.message)

    def test_extreme_overexposure_is_rejected(self):
        pattern = np.indices((256, 256)).sum(axis=0) % 2
        bright = np.where(pattern, 250, 255).astype(np.uint8)
        Image.fromarray(np.repeat(bright[:, :, None], 3, axis=2)).save(self.path)
        result = validate_facial_image(self.path)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertIn("dark or overexposed", result.message)


if __name__ == "__main__":
    unittest.main()

