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


@pytest.mark.parametrize(
    ("text", "quantity", "unit"),
    [
        ("100 grams of dry oats", 100, "g"),
        ("I ate .25 kilograms dry oats.", 250, "grams"),
        ("207 g dry oats", 0.207, "kg"),
        ("1/2 cup dry oats", 0.5, "cup"),
        ("1 / 2 cups dry oats", 0.5, "cup"),
        ("½ cup dry oats", 0.5, "cups"),
        ("1 1/2 cups dry oats", 1.5, "cup"),
        ("1 1 / 2 cups dry oats", 1.5, "cup"),
        ("two cups dry oats", 2, "cup"),
        ("a cup of dry oats", 1, "cup"),
        ("dry oats: 100 g", 100, "g"),
        ("dry oats (100 grams).", 100, "g"),
        ("dry oats 100 g", 100, "g"),
        ("2 dry oats", 2, None),
        ("some cup dry oats", None, "cup"),
        ("some dry oats", None, None),
    ],
)
def test_amount_grounding_preserves_explicit_supported_forms(text, quantity, unit):
    raw = json.dumps({"items": [{"food": "dry oats", "quantity": quantity, "unit": unit}]})
    assert parse_extraction(raw, text) == (mention("dry oats", quantity, unit),)


@pytest.mark.parametrize(
    ("text", "quantity", "unit"),
    [
        ("some dry oats", 100, "g"),
        ("100 kg dry oats", 100, "g"),
        ("100 g dry oats", 100, "kg"),
        ("100 oz dry oats", 100, "g"),
        ("100 g dry oats", None, "kg"),
        ("dry oats", None, "cup"),
        ("1 dry oats", 1, "cup"),
        ("-100 g dry oats", 100, "g"),
        ("−100 g dry oats", 100, "g"),
        ("<100 g dry oats", 100, "g"),
        ("1,050 g dry oats", 50, "g"),
        ("1 050 g dry oats", 50, "g"),
        ("not 100 g dry oats", 100, "g"),
        ("1-2 cups dry oats", 2, "cup"),
        ("1 to 2 cups dry oats", 2, "cup"),
        ("between 1 and 2 cups dry oats", 2, "cup"),
        ("about 100 g dry oats", 100, "g"),
        ("1/0 cup dry oats", 1, "cup"),
        ("dry oats 100 g whole milk", 100, "g"),
        ("100 g dry oats 200 g", 100, "g"),
    ],
)
def test_ungrounded_or_ambiguous_amounts_request_clarification(text, quantity, unit):
    raw = json.dumps({"items": [{"food": "dry oats", "quantity": quantity, "unit": unit}]})
    with pytest.raises(ExtractionError, match="grams"):
        parse_extraction(raw, text)


def test_source_measures_keep_size_and_multiword_identity():
    cases = [
        ("a medium banana", "banana", 1, "medium"),
        ("2 slices whole-wheat bread", "whole-wheat bread", 2, "slice"),
        (
            "1 cup chopped or diced roasted chicken breast",
            "roasted chicken breast",
            1,
            "cup chopped or diced",
        ),
        (
            "1 6 oz container plain whole-milk yogurt",
            "plain whole-milk yogurt",
            1,
            "6 oz container",
        ),
    ]
    for text, food, quantity, unit in cases:
        raw = json.dumps({"items": [{"food": food, "quantity": quantity, "unit": unit}]})
        assert parse_extraction(raw, text) == (mention(food, quantity, unit),)


def test_repeated_foods_bind_separate_amount_occurrences():
    items = [
        {"food": "dry oats", "quantity": 25, "unit": "g"},
        {"food": "dry oats", "quantity": 100, "unit": "g"},
    ]
    text = "25 g dry oats and 100 g dry oats"
    assert parse_extraction(json.dumps({"items": items}), text) == (
        mention("dry oats", 25, "g"),
        mention("dry oats", 100, "g"),
    )
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps({"items": items[::-1]}), text)
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps({"items": [items[1], items[1]]}), "100 g dry oats")


def test_prefix_and_postfix_amounts_stay_with_their_foods():
    items = [
        {"food": "dry oats", "quantity": 25, "unit": "g"},
        {"food": "whole milk", "quantity": 100, "unit": "g"},
    ]
    for text in ("dry oats: 25 g and whole milk: 100 g", "25 g dry oats 100 g whole milk"):
        assert parse_extraction(json.dumps({"items": items}), text) == (
            mention("dry oats", 25, "g"),
            mention("whole milk", 100, "g"),
        )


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


@pytest.mark.parametrize(
    "text,food,quantity,unit,total",
    [
        ("500 g chicken breast", "chicken breast", 500, "g", "600.0"),
        ("I ate 100 grams chicken breast.", "chicken breast", 100, "grams", "120.0"),
        ("chicken breasts: 0.5 kg", "chicken breasts", 0.5, "kg", "600.0"),
        ("150 g cooked white rice and 100 g chicken breast", "chicken breast", 100, "g", "120.0"),
    ],
)
def test_bare_chicken_breast_has_a_labeled_raw_default_with_source_evidence(
    catalog, text, food, quantity, unit, total
):
    result = calculate((mention(food, quantity, unit),), catalog, source_text=text)
    assert result.status == "complete"
    assert result.total_kcal == total
    assert result.items[0]["food"] == food
    assert result.items[0]["fdc_id"] == "171077"
    assert "Assumed raw weight" in result.items[0]["assumption"]
    assert "skinless, boneless meat only" in result.items[0]["assumption"]


@pytest.mark.parametrize(
    "text",
    [
        "100 g cooked chicken breast",
        "100 g grilled chicken breast",
        "100 g raw chicken breast",
        "100 g chicken breast with skin",
        "100 g chicken breast with sauce",
        "100 g breaded chicken breast",
        "not 100 g chicken breast",
        "about 100 g chicken breast",
        "100 g chicken breast and 100 g cooked chicken breast",
        "100 g chicken breast, cooked",
        "100 g chicken breast, grilled",
        "cooked, 100 g chicken breast",
        "grilled\n100 g chicken breast",
        "100 g chicken breast (cooked)",
        "100 g chicken breast, with sauce",
        "100 g chicken breast, air-fried",
        "100 g chicken breast, sous vide",
        "100 g chicken breast, oven baked",
        "100 g chicken breast, with gravy",
        "100 g chicken breast, it is cooked",
        "with gravy, 100 g chicken breast",
    ],
)
def test_dropped_or_ambiguous_source_details_never_become_a_raw_assumption(catalog, text):
    result = calculate((mention("chicken breast", 100, "g"),), catalog, source_text=text)
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.items[0]["assumption"] is None


@pytest.mark.parametrize(
    "food,quantity,unit,text",
    [
        ("chicken breast", None, None, "chicken breast"),
        ("chicken breast", 1, "cup", "1 cup chicken breast"),
        ("chicken breast", 100, "g", None),
        ("chicken", 100, "g", "100 g chicken"),
        ("ground beef", 100, "g", "100 g ground beef"),
    ],
)
def test_raw_default_does_not_fill_unknown_food_amount_unit_or_source(
    catalog, food, quantity, unit, text
):
    result = calculate((mention(food, quantity, unit),), catalog, source_text=text)
    assert result.status == "incomplete"
    assert result.items[0]["assumption"] is None


@pytest.mark.parametrize(
    "preparation", ["raw", "roasted", "grilled", "stewed", "braised", "fried", "rotisserie"]
)
def test_chicken_preparation_word_orders_share_exact_source_identity(catalog, preparation):
    canonical = catalog.resolve(f"{preparation} chicken breast")
    reversed_name = f"chicken breast {preparation}"
    assert catalog.resolve(reversed_name) is canonical
    assert catalog.resolve(f"  CHICKEN   BREAST {preparation.upper()} ") is canonical
    result = calculate((mention(reversed_name, 100, "g"),), catalog)
    assert result.status == "complete"
    assert result.items[0]["food"] == reversed_name
    assert result.items[0]["fdc_id"] == canonical.fdc_id
    assert result.items[0]["assumption"] is None
    assert result.total_kcal == format(canonical.kcal_per_100g, ".1f")


@pytest.mark.parametrize(
    "food",
    [
        "chicken breast grilled with sauce",
        "breaded chicken breast grilled",
        "chicken breast grilled breaded",
        "raw chicken breast grilled",
        "chicken breast grilled raw",
        "breast chicken grilled",
        "chicken breast cooked",
    ],
)
def test_reordered_chicken_aliases_do_not_drop_or_sort_modifiers(catalog, food):
    assert catalog.resolve(food) is None
    assert calculate((mention(food, 100, "g"),), catalog).status == "incomplete"


@pytest.mark.parametrize("reverse_first", [False, True])
def test_generated_chicken_alias_preserves_conflicting_explicit_identity(reverse_first):
    rows = [
        dict(
            fdc_id="1",
            name="grilled chicken breast",
            description="grilled",
            kcal_per_100g="151",
            portions=[],
            aliases=[],
        ),
        dict(
            fdc_id="2",
            name="another food",
            description="explicit reverse alias",
            kcal_per_100g="200",
            portions=[],
            aliases=["chicken breast grilled"],
        ),
    ]
    if reverse_first:
        rows.reverse()
    custom = Catalog(dict(source="test", foods=rows))
    assert custom.resolve("grilled chicken breast").fdc_id == "1"
    assert custom.resolve("chicken breast grilled").fdc_id == "2"


def test_chicken_word_order_alias_requires_exact_canonical_source_alias():
    custom = Catalog(
        dict(
            source="test",
            foods=[
                dict(
                    fdc_id="1",
                    name="grilled skinless chicken breast",
                    description="grilled",
                    kcal_per_100g="151",
                    portions=[],
                    aliases=[],
                )
            ],
        )
    )
    assert custom.resolve("chicken breast grilled") is None
