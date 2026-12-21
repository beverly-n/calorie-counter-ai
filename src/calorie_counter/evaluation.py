import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from calorie_counter.data import digest, read_jsonl
from calorie_counter.domain import (
    ASSUMPTION_POLICY,
    Catalog,
    ExtractionError,
    Mention,
    calculate,
    normalize,
    parse_model_json,
)
from calorie_counter.runtime import SYSTEM_PROMPT
from calorie_counter.service import MealService


def item_tuple(item: dict) -> tuple:
    quantity = item["quantity"]
    return (
        normalize(item["food"]),
        None if quantity is None else Decimal(str(quantity)),
        None if item["unit"] is None else normalize(item["unit"]),
    )


def score_items(expected: list[dict], predicted: list[dict]) -> dict:
    expected_items = [item_tuple(item) for item in expected]
    predicted_items = [item_tuple(item) for item in predicted]
    food_correct = (
        Counter(item[0] for item in expected_items) & Counter(item[0] for item in predicted_items)
    ).total()
    quantity_correct = (
        Counter(item[:2] for item in expected_items) & Counter(item[:2] for item in predicted_items)
    ).total()
    unit_correct = (
        Counter((item[0], item[2]) for item in expected_items)
        & Counter((item[0], item[2]) for item in predicted_items)
    ).total()
    return {
        "expected_items": len(expected),
        "predicted_items": len(predicted),
        "food_correct": food_correct,
        "quantity_correct": quantity_correct,
        "unit_correct": unit_correct,
        "false_positives": len(predicted) - food_correct,
        "missed_items": len(expected) - food_correct,
        "exact_items": Counter(expected_items) == Counter(predicted_items),
    }


def expected_application(case: dict, catalog: Catalog) -> dict:
    if case["expected_status"] == "input_error":
        return {"status": "input_error", "total_kcal": None, "known_subtotal_kcal": None}
    mentions = tuple(
        Mention(
            item["food"],
            None if item["quantity"] is None else Decimal(str(item["quantity"])),
            item["unit"],
        )
        for item in case["items"]
    )
    return calculate(mentions, catalog, source_text=case["text"]).as_dict()


def evaluate(service: MealService, cases: list[dict], metadata: dict | None = None) -> dict:
    records = []
    sums = Counter()
    extraction_case_count = sum(case["expected_status"] != "input_error" for case in cases)
    for case in cases:
        predicted = service.analyze(case["text"])
        expected = expected_application(case, service.catalog)
        extraction_case = case["expected_status"] != "input_error"
        extracted_items = []
        schema_valid = False
        schema_failure = False
        if extraction_case and predicted.get("raw_output") is not None:
            try:
                mentions = parse_model_json(predicted["raw_output"])
            except ExtractionError:
                schema_failure = True
            else:
                schema_valid = True
                extracted_items = [mention.as_dict() for mention in mentions]
        score = score_items(case["items"] if extraction_case else [], extracted_items)
        score["complete_extraction_correct"] = (
            extraction_case and schema_valid and score["exact_items"]
        )
        score["application_correct"] = (
            not extraction_case or score["complete_extraction_correct"]
        ) and all(
            predicted.get(key) == expected.get(key)
            for key in ("status", "total_kcal", "known_subtotal_kcal")
        )
        score["parse_failure"] = schema_failure
        score["grounding_failure"] = schema_valid and predicted["status"] == "model_error"
        score["model_failure"] = predicted["status"] == "model_error"
        for key, value in score.items():
            if key != "exact_items":
                sums[key] += value
        records.append(
            {
                "id": case["id"],
                "text": case["text"],
                "expected": expected,
                "frozen_expected_status": case["expected_status"],
                "expected_items": case["items"],
                "predicted_items": extracted_items,
                "predicted": predicted,
                "scores": score,
            }
        )
    expected_count, predicted_count = sums["expected_items"], sums["predicted_items"]
    rates = {
        f"{field}_recall": {
            "numerator": sums[f"{field}_correct"],
            "denominator": expected_count,
            "value": sums[f"{field}_correct"] / expected_count if expected_count else None,
        }
        for field in ("food", "quantity", "unit")
    }
    rates["food_precision"] = {
        "numerator": sums["food_correct"],
        "denominator": predicted_count,
        "value": sums["food_correct"] / predicted_count if predicted_count else None,
    }
    for field, denominator in (
        ("complete_extraction_correct", extraction_case_count),
        ("application_correct", len(cases)),
    ):
        rates[field] = {
            "numerator": sums[field],
            "denominator": denominator,
            "value": sums[field] / denominator if denominator else None,
        }
    catalog = {
        "source": service.catalog.source,
        "aliases": {alias: food.fdc_id for alias, food in service.catalog.aliases.items()},
        "foods": {
            food.fdc_id: {
                "name": food.name,
                "description": food.description,
                "kcal_per_100g": str(food.kcal_per_100g),
                "portions": {
                    alias: {
                        "grams_per_unit": str(portion.grams_per_unit),
                        "source_id": portion.source_id,
                        "source_modifier": portion.source_modifier,
                    }
                    for alias, portion in food.portions.items()
                },
            }
            for food in service.catalog.foods
        },
    }
    catalog_sha256 = hashlib.sha256(
        json.dumps(catalog, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "metadata": (metadata or {})
        | {
            "catalog_sha256": catalog_sha256,
            "catalog_food_count": len(service.catalog.foods),
            "assumption_policy": ASSUMPTION_POLICY,
        },
        "prompt": SYSTEM_PROMPT,
        "case_count": len(cases),
        "extraction_case_count": extraction_case_count,
        "counts": dict(sums),
        "rates": rates,
        "cases": records,
        "measurement_notes": [
            "Correctness uses the identical frozen cases; do not tune or select on these cases.",
            "Field scores independently intersect food, food+quantity and food+unit multisets; "
            "null equals missing.",
            "Model extraction scores exclude input_error cases; "
            "application scores include all cases.",
            "Schema-valid predictions are scored even when grounding rejects them for app use.",
            "parse_failure counts invalid JSON/schema; grounding_failure counts schema-valid "
            "outputs rejected because a food is absent from the input.",
            "An extra or missing item makes complete extraction and application incorrect.",
            "Generation latency excludes model load; load time is recorded separately.",
            "MLX peak allocation includes model memory after reset; RSS is process lifetime peak.",
            "Mocked model tests establish pipeline behavior, not model accuracy.",
            "Application expectations use the evaluated catalog. frozen_expected_status retains "
            "the original experiment's status label.",
            "Application scores with different catalog_sha256 or assumption_policy values "
            "do not isolate model changes.",
        ],
    }


def evaluate_file(service: MealService, cases_path: Path, output: Path, metadata: dict) -> dict:
    result = evaluate(
        service, read_jsonl(cases_path), metadata | {"cases_sha256": digest(cases_path)}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result
