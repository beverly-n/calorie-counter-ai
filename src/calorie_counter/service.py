from dataclasses import asdict

from calorie_counter.domain import (
    Catalog,
    ExtractionError,
    InputError,
    calculate,
    parse_extraction,
    validate_input,
)
from calorie_counter.runtime import Generator


class MealService:
    def __init__(self, model: Generator, catalog: Catalog | None = None):
        self.model = model
        self.catalog = catalog or Catalog.bundled()

    def extract(self, text: str) -> dict:
        try:
            text = validate_input(text)
        except InputError as exc:
            return {"status": "input_error", "items": [], "message": str(exc), "raw_output": None}
        try:
            generation = self.model.generate(text)
        except Exception as exc:
            return {
                "status": "model_error",
                "items": [],
                "message": f"Model unavailable or generation failed: {type(exc).__name__}: {exc}",
                "raw_output": None,
            }
        try:
            mentions = parse_extraction(generation.text, text)
        except ExtractionError as exc:
            return {
                "status": "model_error",
                "items": [],
                "message": str(exc),
                "raw_output": generation.text,
                "metrics": asdict(generation) | {"text": None},
            }
        return {
            "status": "ok",
            "items": [item.as_dict() for item in mentions],
            "message": "",
            "raw_output": generation.text,
            "metrics": asdict(generation) | {"text": None},
        }

    def analyze(self, text: str) -> dict:
        extraction = self.extract(text)
        if extraction["status"] != "ok":
            return extraction | {"total_kcal": None, "known_subtotal_kcal": None}
        mentions = parse_extraction(extraction["raw_output"], text)
        return calculate(
            mentions, self.catalog, extraction["raw_output"], source_text=text
        ).as_dict() | {"metrics": extraction["metrics"]}
