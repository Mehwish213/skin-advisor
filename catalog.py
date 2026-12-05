import ast
import csv
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import (
    CATALOG_PATH,
    CONCERN_TERMS,
    MAX_PRODUCT_RECOMMENDATIONS,
    SUN_PROTECTION_HIGHLIGHT,
)


class ProductCatalogError(RuntimeError):
    """Raised when the local product catalog is missing or unusable."""


@dataclass(frozen=True)
class ProductMatch:
    name: str
    brand: str
    reason: str
    catalog_notes: tuple[str, ...]
    price_usd: float | None
    rating: float | None
    reviews: float | None


@dataclass(frozen=True)
class _Product:
    name: str
    brand: str
    category: str
    highlights: tuple[str, ...]
    ingredients: tuple[str, ...]
    price_usd: float | None
    rating: float | None
    reviews: float | None


def _as_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _parse_list_field(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return (value,)
    if isinstance(parsed, (list, tuple)):
        return tuple(str(item) for item in parsed if str(item).strip())
    return (value,)


def _catalog_notes(ingredients: Iterable[str]) -> tuple[str, ...]:
    ingredient_text = " ".join(ingredients).casefold()
    notes = []
    if "fragrance" in ingredient_text or "parfum" in ingredient_text:
        notes.append("Catalog ingredients list fragrance/parfum.")

    cues = (
        ("glycolic acid", "glycolic acid"),
        ("retinol", "retinol"),
        ("niacinamide", "niacinamide"),
        ("ascorbic acid", "ascorbic acid"),
    )
    notes.extend(
        f"Catalog ingredients mention {label}."
        for term, label in cues
        if term in ingredient_text
    )
    return tuple(notes)


def _declared_skin_types(highlights: Iterable[str]) -> set[str]:
    found: set[str] = set()
    aliases = {
        "oily": "oily",
        "dry": "dry",
        "combo": "combination",
        "combination": "combination",
        "normal": "normal",
        "sensitive": "sensitive",
    }
    for highlight in highlights:
        match = re.search(r"\bbest for (.+?)\s+skin\b", highlight, flags=re.IGNORECASE)
        if not match:
            continue
        for token in re.findall(
            r"\b(oily|dry|combo|combination|normal|sensitive)\b",
            match.group(1),
            flags=re.IGNORECASE,
        ):
            found.add(aliases[token.casefold()])
    return found


def _reason(
    product: _Product,
    concern_terms: tuple[str, ...],
    skin_type: str,
) -> str:
    matched_highlights = [
        highlight
        for highlight in product.highlights
        if any(term in highlight.casefold() for term in concern_terms)
    ]
    matched_name = any(term in product.name.casefold() for term in concern_terms)

    reasons: list[str] = []
    if matched_highlights:
        reasons.append(f'The catalog highlight says "{matched_highlights[0]}".')
    elif matched_name:
        reasons.append(
            f'The catalog product name contains "{next(term for term in concern_terms if term in product.name.casefold())}".'
        )

    if "dark spots" in concern_terms:
        sun_protection_highlight = next(
            (
                highlight
                for highlight in product.highlights
                if SUN_PROTECTION_HIGHLIGHT in highlight.casefold()
            ),
            None,
        )
        if sun_protection_highlight:
            reasons.append(f'The catalog also lists "{sun_protection_highlight}".')

    if skin_type.casefold() != "not sure":
        matching_skin_highlight = next(
            (
                highlight
                for highlight in product.highlights
                if "best for" in highlight.casefold()
                and skin_type.casefold() in _declared_skin_types((highlight,))
            ),
            None,
        )
        if matching_skin_highlight:
            reasons.append(
                f'The catalog also lists "{matching_skin_highlight}" for your selected skin type.'
            )
    return " ".join(reasons)


class ProductCatalog:
    def __init__(self, path: Path = CATALOG_PATH) -> None:
        if not path.is_file():
            raise ProductCatalogError(
                f"Product catalog was not found at {path}. "
                "Place products.csv in skin_advisor\\data\\."
            )

        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                columns = set(reader.fieldnames or ())
                required = {"product_name", "primary_category"}
                missing = required - columns
                if missing:
                    raise ProductCatalogError(
                        "Product catalog is missing required columns: "
                        + ", ".join(sorted(missing))
                    )
                if not ({"product_name", "highlights"} & columns):
                    raise ProductCatalogError(
                        "Product catalog has no usable product-name or highlight fields."
                    )
                self._products = tuple(
                    _Product(
                        name=(row.get("product_name") or "").strip(),
                        brand=(row.get("brand_name") or "").strip(),
                        category=(row.get("primary_category") or "").strip(),
                        highlights=_parse_list_field(row.get("highlights")),
                        ingredients=_parse_list_field(row.get("ingredients")),
                        price_usd=_as_float(row.get("price_usd")),
                        rating=_as_float(row.get("rating")),
                        reviews=_as_float(row.get("reviews")),
                    )
                    for row in reader
                    if (row.get("product_name") or "").strip()
                )
        except ProductCatalogError:
            raise
        except (OSError, UnicodeError, csv.Error) as exc:
            raise ProductCatalogError(f"Unable to read product catalog: {exc}") from exc

        if not self._products:
            raise ProductCatalogError("Product catalog contains no usable product rows.")

        reviewed_products = [
            product
            for product in self._products
            if product.rating is not None
            and product.reviews is not None
            and product.reviews > 0
        ]
        total_reviews = sum(product.reviews for product in reviewed_products)
        self._rating_prior = (
            sum(product.rating * product.reviews for product in reviewed_products)
            / total_reviews
            if total_reviews
            else None
        )
        self._rating_prior_count = (
            statistics.median(product.reviews for product in reviewed_products)
            if reviewed_products
            else 0
        )

    def _adjusted_rating(self, product: _Product) -> float:
        if product.rating is None:
            return -1.0
        if (
            product.reviews is None
            or product.reviews <= 0
            or self._rating_prior is None
            or self._rating_prior_count <= 0
        ):
            return self._rating_prior if self._rating_prior is not None else product.rating
        return (
            product.rating * product.reviews
            + self._rating_prior * self._rating_prior_count
        ) / (product.reviews + self._rating_prior_count)

    def recommend(
        self,
        concern: str,
        skin_type: str = "Not sure",
        limit: int = MAX_PRODUCT_RECOMMENDATIONS,
    ) -> tuple[ProductMatch, ...]:
        terms = CONCERN_TERMS.get(concern, ())
        normalized_skin_type = skin_type.casefold()
        if concern == "Normal Skin":
            if normalized_skin_type == "not sure":
                return ()
            terms = ()
        elif not terms:
            return ()

        matches: list[tuple[tuple[float, float, float], _Product, str]] = []
        for product in self._products:
            if product.category.casefold() != "skincare":
                continue

            searchable = " ".join((product.name, *product.highlights)).casefold()
            concern_matches = tuple(term for term in terms if term in searchable)
            if concern != "Normal Skin" and not concern_matches:
                continue
            matched_highlights = any(
                any(term in highlight.casefold() for term in terms)
                for highlight in product.highlights
            )
            matched_name = any(term in product.name.casefold() for term in terms)
            has_sun_protection_highlight = any(
                SUN_PROTECTION_HIGHLIGHT in highlight.casefold()
                for highlight in product.highlights
            )

            if normalized_skin_type != "not sure":
                if normalized_skin_type not in _declared_skin_types(product.highlights):
                    continue

            reason = _reason(product, concern_matches, skin_type)
            if concern == "Normal Skin":
                matching_highlight = next(
                    highlight
                    for highlight in product.highlights
                    if "best for" in highlight.casefold()
                    and normalized_skin_type in _declared_skin_types((highlight,))
                )
                reason = (
                    f'The catalog highlight says "{matching_highlight}" for your '
                    "selected skin type."
                )

            score = (
                float(matched_highlights),
                float(concern == "Pigmentation" and has_sun_protection_highlight),
                self._adjusted_rating(product),
                product.reviews if product.reviews is not None else -1.0,
                float(matched_name),
            )
            matches.append((score, product, reason))

        matches.sort(key=lambda item: item[0], reverse=True)
        return tuple(
            ProductMatch(
                name=product.name,
                brand=product.brand,
                reason=reason,
                catalog_notes=_catalog_notes(product.ingredients),
                price_usd=product.price_usd,
                rating=product.rating,
                reviews=product.reviews,
            )
            for _, product, reason in matches[: max(0, limit)]
        )

