from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
MODEL_PATH = PACKAGE_DIR / "models" / "best_skin_model.pth"
CATALOG_PATH = PACKAGE_DIR / "data" / "products.csv"

CLASS_NAMES = (
    "Acne",
    "Eczema",
    "Normal Skin",
    "Pigmentation",
)

IMAGE_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
CONFIDENCE_THRESHOLD = 0.70

VALIDATION_SAMPLES = 111
VALIDATION_ACCURACY = 0.8198
VALIDATION_MACRO_F1 = 0.82
VALIDATION_WEIGHTED_F1 = 0.82
CLASS_VALIDATION_METRICS = {
    "Acne": {"precision": 0.84, "recall": 0.90, "f1": 0.87, "support": 29},
    "Eczema": {"precision": 0.81, "recall": 0.78, "f1": 0.79, "support": 32},
    "Normal Skin": {"precision": 0.68, "recall": 0.81, "f1": 0.74, "support": 21},
    "Pigmentation": {
        "precision": 0.96,
        "recall": 0.79,
        "f1": 0.87,
        "support": 29,
    },
}

MIN_IMAGE_SIDE = 96
MIN_LAPLACIAN_VARIANCE = 12.0
MAX_CLIPPED_PIXEL_FRACTION = 0.85

SEVERE_PAIN_THRESHOLD = 7
MAX_PRODUCT_RECOMMENDATIONS = 3
SUN_PROTECTION_HIGHLIGHT = "spf"

CONCERN_TERMS = {
    "Acne": ("acne/blemishes", "acne", "blemish"),
    "Eczema": ("eczema",),
    "Pigmentation": ("dark spots", "discoloration", "pigmentation"),
}

