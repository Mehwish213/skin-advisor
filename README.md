# Glowra AI Skin Advisor

This is a local-only Gradio feature using the supplied `best_skin_model.pth` and
the catalog at `data/products.csv`. It does not call an LLM, external API, or
online product service. The UI binds to `127.0.0.1` with sharing disabled.

## Run

From the workspace root:

```powershell
python -m pip install -r skin_advisor\requirements.txt
python -m skin_advisor.app
```

The model must be at `skin_advisor\models\best_skin_model.pth`; the catalog must
be at `skin_advisor\data\products.csv`. The supplied checkpoint is a PyTorch
state dictionary that strictly matches a four-output torchvision EfficientNet-B0
head. The training notebook confirms `ImageFolder` class order: Acne, Eczema,
Normal Skin, Pigmentation. Input preprocessing matches that notebook:
RGB, resize to 224×224, convert to a tensor, then normalize with ImageNet mean
`[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.

The notebook reports 81.98% accuracy and macro-F1 0.82 on 111 validation images.
Its per-class precision/recall/F1 values are Acne 0.84/0.90/0.87,
Eczema 0.81/0.78/0.79, Normal Skin 0.68/0.81/0.74, and
Pigmentation 0.96/0.79/0.87. These are dataset-level results, not a guarantee
about an individual image. The displayed per-image score is the model's softmax
output; the notebook does not include calibration data, so it is not a calibrated
probability. The report also shows the validation precision of the predicted
class as a dataset-level reference, not as the probability for an individual
image.

Product matches come only from skincare rows whose catalog highlights or names
match the predicted concern. If a skin type is selected, products without a
matching “Best for” highlight are excluded. Catalog ratings are adjusted toward
the catalog-wide review-weighted mean using the catalog median review count, so
perfect ratings with very few reviews are not treated as equally strong evidence.
Pigmentation matches with an SPF highlight are prioritized; this reflects catalog
fields, not a medical efficacy claim. When skin type is unknown, the report says
the matches are not personalized and shows ingredient cues that are present in
the CSV.

The local image gate checks image readability, minimum size, blur, exposure, and
multiple facial-feature cues. It fails closed: ambiguous images do not reach
skin inference. Since feature detectors can miss cheek/nose crops or produce
false positives, this is a cautious gate—not a guarantee that every facial crop
will be accepted. The low-score cutoff is a software heuristic, not clinically
calibrated. A dermatologist is the appropriate source for medical advice.

## Tests

```powershell
python -m unittest discover -s skin_advisor\tests
```

