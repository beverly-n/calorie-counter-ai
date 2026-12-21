import json
from decimal import Decimal

import pytest

from calorie_counter.domain import (
    Catalog,
    ExtractionError,
    InputError,
    Mention,
    calculate,
    parse_extraction,
    parse_model_json,
    validate_input,
)


@pytest.fixture
def catalog():
    return Catalog.bundled()


def mention(food, quantity=None, unit=None):
    return Mention(food, None if quantity is None else Decimal(str(quantity)), unit)


def test_complete_meal_uses_decimal_calories_and_source_identity(catalog):
    result = calculate(
        (mention("cooked white rice", 150, "g"), mention("roasted chicken breast", 100, "g")),
        catalog,
    ).as_dict()
    assert result["status"] == "complete"
    assert result["total_kcal"] == "360.0"
    assert [row["fdc_id"] for row in result["items"]] == ["168878", "171477"]
    assert result["items"][0]["grams"] == "150"


def test_supported_source_measures_are_food_specific(catalog):
    result = calculate(
        (
            mention("smooth peanut butter with salt", 1, "tbsp"),
            mention("banana", 2, "medium"),
            mention("whole-wheat bread", 1, "slice"),
        ),
        catalog,
    ).as_dict()
    assert [row["grams"] for row in result["items"]] == ["16", "236", "32"]
    assert [row["source_portion_id"] for row in result["items"]] == ["94049", "93515", "91108"]
    assert result["total_kcal"] == "386.4"


def test_kilograms_and_duplicate_foods_are_all_counted(catalog):
    result = calculate((mention("dry oats", ".01", "kg"), mention("dry oats", 10, "g")), catalog)
    assert result.total_kcal == "75.8"
    assert len(result.items) == 2


@pytest.mark.parametrize(
    "food",
    [
        "rice",
        "raw rice",
        "chicken",
        "chicken broth",
        "banana bread",
        "apple pie",
        "peanut butter",
        "milk",
    ],
)
def test_unknown_and_ambiguous_foods_do_not_inherit_substring_calories(catalog, food):
    result = calculate((mention(food, 100, "g"), mention("whole milk", 100, "g")), catalog)
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.known_subtotal_kcal == "61.0"
    assert result.items[0]["kcal"] is None
    assert result.items[0]["uncounted_reason"]


@pytest.mark.parametrize(
    "item",
    [
        mention("dry oats"),
        mention("banana", 1),
        mention("roasted chicken breast", 1, "cup"),
        mention("whole milk", 1, "serving"),
    ],
)
def test_no_assumed_portions_and_incomplete_zero_is_labeled(catalog, item):
    result = calculate((item,), catalog)
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.known_subtotal_kcal == "0.0"
    assert result.items[0]["kcal"] is None


def test_empty_extraction_is_an_incomplete_meal(catalog):
    assert calculate((), catalog).status == "incomplete"


def test_display_rounds_after_summing_full_precision(catalog):
    result = calculate(tuple(mention("banana", ".1", "g") for _ in range(3)), catalog)
    assert result.total_kcal == "0.3"
    assert [row["kcal"] for row in result.items] == ["0.1"] * 3


@pytest.mark.parametrize("text", ["", "   ", "x" * 1201, None])
def test_input_limits(text):
    with pytest.raises(InputError):
        validate_input(text)
    assert validate_input("  100 g banana  ") == "100 g banana"


def test_parse_exact_json_with_fractions_already_converted_by_model():
    raw = '{"items":[{"food":"dry oats","quantity":0.5,"unit":"CUP"}]}'
    items = parse_extraction(raw, "1/2 cup dry oats")
    assert items == (mention("dry oats", ".5", "cup"),)
    assert items[0].as_dict()["quantity"] == "0.5"


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '```json\n{"items":[]}\n```',
        "[]",
        '{"items": [], "total": 10}',
        '{"items": {}}',
        '{"items":[{}]}',
        '{"items":[{"food":"banana","quantity":1,"unit":"g","kcal":1}]}',
        '{"items":[{"food":"banana","quantity":true,"unit":"g"}]}',
        '{"items":[{"food":"banana","quantity":0,"unit":"g"}]}',
        '{"items":[{"food":"banana","quantity":-1,"unit":"g"}]}',
        '{"items":[{"food":"banana","quantity":NaN,"unit":"g"}]}',
        '{"items":[{"food":"banana","quantity":1e99999,"unit":"g"}]}',
        '{"items":[{"food":"banana","quantity":"1","unit":"g"}]}',
        '{"items":[{"food":"","quantity":1,"unit":"g"}]}',
        '{"items":[{"food":1,"quantity":1,"unit":"g"}]}',
        '{"items":[{"food":"banana","quantity":1,"unit":1}]}',
        '{"items":[{"food":"banana","quantity":1,"unit":""}]}',
        '{"items":[{"food":"tofu","quantity":1,"unit":"g"}]}',
        '{"items":[{"food":"ban","quantity":1,"unit":"g"}]}',
        json.dumps({"items": [{"food": "banana", "quantity": 1, "unit": "g"}] * 21}),
    ],
)
def test_bad_or_ungrounded_model_json_is_rejected_without_fallback(raw):
    with pytest.raises(ExtractionError):
        parse_extraction(raw, "100 g banana")


def test_parse_missing_amount_keeps_nulls():
    assert parse_extraction(
        '{"items":[{"food":"banana","quantity":null,"unit":null}]}', "banana"
    ) == (mention("banana"),)


def test_schema_readable_predictions_remain_available_without_weakening_app_grounding():
    raw = '{"items":[{"food":" tofu ","quantity":100,"unit":" G "}]}'
    assert parse_model_json(raw) == (mention("tofu", 100, "g"),)
    with pytest.raises(ExtractionError):
        parse_extraction(raw, "100 g banana")


def test_catalog_aliases_and_portions_are_immutable(catalog):
    assert catalog.resolve("  COOKED   WHITE RICE ").fdc_id == "168878"
    with pytest.raises(TypeError):
        catalog.aliases["banana"] = None
    with pytest.raises(TypeError):
        catalog.resolve("banana").portions["serving"] = None
    with pytest.raises(ValueError):
        Catalog(
            {
                "source": "test",
                "foods": [
                    {
                        "fdc_id": "1",
                        "name": "a",
                        "description": "a",
                        "kcal_per_100g": "1",
                        "portions": [],
                        "aliases": ["a", "a"],
                    }
                ],
            }
        )


def test_every_advertised_catalog_name_resolves_to_its_own_food(catalog):
    for food in catalog.foods:
        assert catalog.resolve(food.name) is food
        raw = json.dumps({"items": [{"food": food.name, "quantity": 100, "unit": "g"}]})
        result = calculate(parse_extraction(raw, f"100 g {food.name}"), catalog)
        assert result.status == "complete"
        assert result.items[0]["fdc_id"] == food.fdc_id


@pytest.mark.parametrize(
    ("second_name", "second_alias"),
    [("second", "one"), ("first", "two"), ("second", "first"), ("one", "two")],
)
def test_catalog_rejects_cross_record_name_and_alias_collisions(second_name, second_alias):
    rows = [
        {
            "fdc_id": str(index),
            "name": name,
            "description": name,
            "kcal_per_100g": "1",
            "portions": [],
            "aliases": [alias],
        }
        for index, (name, alias) in enumerate([("first", "one"), (second_name, second_alias)])
    ]
    with pytest.raises(ValueError):
        Catalog({"source": "test", "foods": rows})
